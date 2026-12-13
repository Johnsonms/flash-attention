# SM90 bf16 Q against an fp8 e4m3 paged K/V cache (in-kernel dequant), head dims 256 and 512.
# Compared against fp32 attention on the dequantized cache, with per-(request, kv head) scales.
import math
import os

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute.interface import TensorwiseScales, _flash_attn_fwd
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 FP8 K/V")


def fp8_kv_inputs(lengths, q_len, page_size, dim, seed=0):
    """32 q heads; 4 kv heads at hd 512, 16 at hd 256."""
    torch.manual_seed(seed)
    batch, q_heads, kv_heads = len(lengths), 32, {512: 4, 256: 16}[dim]
    pages_per_seq = (max(lengths) + page_size - 1) // page_size
    table = torch.randperm(batch * pages_per_seq, device="cuda")
    cache_shape = (batch * pages_per_seq, page_size, kv_heads, dim)
    return dict(
        q=torch.randn(batch * q_len, q_heads, dim, device="cuda").bfloat16() * 0.3,
        k=torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn),
        v=torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn),
        page_table=table.reshape(batch, -1).int(),
        cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.arange(0, (batch + 1) * q_len, q_len, device="cuda").int(),
        # Distinct per (request, kv head), so a wrong scale index fails.
        k_scale=torch.rand(batch, kv_heads, device="cuda") * 0.25 + 0.25,
        v_scale=torch.rand(batch, kv_heads, device="cuda") * 1.5 + 0.5,
    )


def fp8_kv_reference(inputs, q_len, window=None, q_scale=None, score_fn=None, return_lse=False):
    """fp32 causal (optionally sliding-window) attention over the dequantized cache. q_scale
    (batch, kv heads) dequantizes Q; score_fn applies to the scores before masking."""
    q, k, v, table = (inputs[n] for n in ("q", "k", "v", "page_table"))
    kv_heads, dim = k.shape[-2:]
    group = q.shape[1] // kv_heads
    outs, lses = [], []
    for b, length in enumerate(inputs["cache_seqlens"].tolist()):
        # Gather as bytes: advanced indexing has no fp8 kernel.
        kb, vb = [
            x.view(torch.uint8)[table[b].long()].view(x.dtype).reshape(-1, kv_heads, dim)[:length].float()
            * inputs[name][b][None, :, None]
            for x, name in ((k, "k_scale"), (v, "v_scale"))
        ]
        kb, vb = kb.repeat_interleave(group, dim=1), vb.repeat_interleave(group, dim=1)
        qb = q[b * q_len : (b + 1) * q_len].float()
        if q_scale is not None:
            qb = qb * q_scale[b].repeat_interleave(group)[None, :, None]
        pos = torch.arange(q_len, device="cuda") + length - q_len
        keys = torch.arange(length, device="cuda")
        for start in range(0, q_len, 512):
            rows = pos[start : start + 512]
            scores = torch.einsum("qhd,khd->hqk", qb[start : start + 512], kb)
            if score_fn is not None:
                scores = score_fn(scores)
            mask = keys[None, :] <= rows[:, None]
            if window is not None:
                mask &= keys[None, :] >= rows[:, None] - window
            scores.masked_fill_(~mask[None], -torch.inf)
            outs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vb))
            lses.append(torch.logsumexp(scores, dim=-1))
    if return_lse:
        # LSE layout of the varlen interface: (heads, total_q).
        return torch.cat(outs), torch.cat(lses, dim=1)
    return torch.cat(outs)


# (page_size, q_len, cache lengths, num_splits, intra_wg_overlap): TMA (page 64) and cp.async
# (page 1) producers, both consumer schedules, split with an empty split, decode, MTP verify,
# chunked prefill over a cached prefix.
CASES = [
    (1, 1, (7, 1103), 1, True),
    (64, 1, (7, 1103), 3, True),
    (64, 5, (9, 1103), 1, False),
    (1, 5, (9, 1103), 3, False),
    (64, 1024, (1100, 2000), 1, True),
]


@pytest.mark.parametrize("dim,window", [(512, None), (256, 1023)])
@pytest.mark.parametrize("page_size,q_len,lengths,num_splits,overlap", CASES)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fp8_kv_matches_dequantized_reference(dim, window, page_size, q_len, lengths, num_splits, overlap):
    inputs = fp8_kv_inputs(lengths, q_len, page_size, dim, seed=q_len)
    out = _flash_attn_fwd(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        seqused_k=inputs["cache_seqlens"],
        max_seqlen_q=q_len,
        page_table=inputs["page_table"],
        softmax_scale=1.0,
        causal=True,
        window_size_left=window,
        scales=TensorwiseScales(k=inputs["k_scale"], v=inputs["v_scale"]),
        num_splits=num_splits,
        intra_wg_overlap=overlap,
    )[0]
    if is_fake_mode():
        return
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), fp8_kv_reference(inputs, q_len, window), atol=0.01, rtol=0.01)


def test_sm90_fp8_kv_rejects_smem_pv():
    """The fp8 staging tile needs P in registers; an explicit SS PV is refused."""
    inputs = fp8_kv_inputs((65,), q_len=1, page_size=64, dim=512)
    with pytest.raises(NotImplementedError, match="mma_pv_is_rs=False"):
        _flash_attn_fwd(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            seqused_k=inputs["cache_seqlens"],
            max_seqlen_q=1,
            page_table=inputs["page_table"],
            causal=True,
            mma_pv_is_rs=False,
        )


def run_fp8_kv(inputs, q_len, **kwargs):
    return _flash_attn_fwd(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        cu_seqlens_q=inputs["cu_seqlens_q"],
        seqused_k=inputs["cache_seqlens"],
        max_seqlen_q=q_len,
        page_table=inputs["page_table"],
        softmax_scale=1.0,
        causal=True,
        **kwargs,
    )


@pytest.mark.parametrize("dim", [256, 512])
@pytest.mark.parametrize("num_splits", [1, 3])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fp8_kv_q_descale_and_lse(dim, num_splits):
    """scales.q dequantizes Q per (request, kv head) into the score scale; the LSE is that of the
    dequantized scores, also through the split combine."""
    q_len = 5
    inputs = fp8_kv_inputs((9, 1103), q_len, 64, dim, seed=11)
    q_scale = torch.rand(2, inputs["k_scale"].shape[1], device="cuda") * 1.5 + 0.5
    out, lse = run_fp8_kv(
        inputs,
        q_len,
        scales=TensorwiseScales(q=q_scale, k=inputs["k_scale"], v=inputs["v_scale"]),
        num_splits=num_splits,
        return_lse=True,
    )[:2]
    if is_fake_mode():
        return
    ref, ref_lse = fp8_kv_reference(inputs, q_len, q_scale=q_scale, return_lse=True)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse, ref_lse, atol=2e-3, rtol=1e-4)


@cute.jit
def _halve_score(scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
    return scores * cutlass.Float32(0.5)


@pytest.mark.parametrize("dim", [256, 512])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fp8_kv_score_mod(dim):
    """score_mod sees the dequantized, scaled scores, as on the 16-bit path."""
    q_len = 5
    inputs = fp8_kv_inputs((9, 700), q_len, 64, dim, seed=12)
    out = run_fp8_kv(
        inputs,
        q_len,
        scales=TensorwiseScales(k=inputs["k_scale"], v=inputs["v_scale"]),
        score_mod=_halve_score,
    )[0]
    if is_fake_mode():
        return
    ref = fp8_kv_reference(inputs, q_len, score_fn=lambda s: s * 0.5)
    torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)


@pytest.mark.parametrize("member", ["q", "k", "v"])
def test_sm90_fp8_kv_rejects_bad_scale_shape(member):
    """A descale must be (batch, kv heads) fp32."""
    inputs = fp8_kv_inputs((9, 100), 1, 64, 512)
    bad = torch.ones(2, inputs["k_scale"].shape[1] + 1, device="cuda")
    with pytest.raises((AssertionError, ValueError), match=f"scales.{member}"):
        run_fp8_kv(inputs, 1, scales=TensorwiseScales(**{member: bad}))


@pytest.mark.parametrize("tile_mn", [(128, 112), (128, 96)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fp8_kv_explicit_tile_hdim256(tile_mn):
    """Explicit hd 256 tiles that fit the FP8 layout (one 16-bit stage plus the FP8 staging tile)
    but not two 16-bit stages run."""
    q_len = 5
    inputs = fp8_kv_inputs((9, 1103), q_len, 64, 256, seed=13)
    out = run_fp8_kv(
        inputs,
        q_len,
        scales=TensorwiseScales(k=inputs["k_scale"], v=inputs["v_scale"]),
        tile_mn=tile_mn,
    )[0]
    if is_fake_mode():
        return
    torch.testing.assert_close(out.float(), fp8_kv_reference(inputs, q_len), atol=0.01, rtol=0.01)
