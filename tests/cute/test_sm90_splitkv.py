# SM90 SplitKV: each case asserts the split count the forward selected (so a silent unsplit run
# cannot pass) and compares against an fp32 PyTorch reference.
import math
from contextlib import contextmanager
from unittest import mock

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import utils
from flash_attn.cute.config import num_splits_heuristic, select_fwd_config
from flash_attn.cute.interface import _flash_attn_fwd, get_scheduler_metadata

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 SplitKV")


@contextmanager
def selected_config():
    selected = {}

    def capture(inputs):
        selected["inputs"] = inputs
        selected["config"] = select_fwd_config(inputs)
        return selected["config"]

    with mock.patch("flash_attn.cute.interface.select_fwd_config", side_effect=capture):
        yield selected


def reference(q, k, v, causal=False, window=(None, None), score_fn=None, mask=None):
    """q (b, sq, h, d), k (b, sk, hk, d), v (b, sk, hk, dv); bottom-right aligned masks."""
    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    k = k.repeat_interleave(h // hk, dim=2).float()
    v = v.repeat_interleave(h // hk, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) / math.sqrt(d)
    if score_fn is not None:
        s = score_fn(s)
    qi = torch.arange(sq, device=q.device)[:, None] + sk - sq
    ki = torch.arange(sk, device=q.device)[None, :]
    keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    wl, wr = window
    if causal:
        wr = 0
    if wr is not None:
        keep &= ki <= qi + wr
    if wl is not None:
        keep &= ki >= qi - wl
    keep = keep.expand(b, h, sq, sk)
    if mask is not None:
        keep = keep & mask
    s = s.masked_fill(~keep, float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bhqk,bkhd->bqhd", p, v), torch.logsumexp(s, dim=-1)


def check(out, lse, ref_out, ref_lse, dtype):
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    assert (out.float() - ref_out).abs().max().item() <= atol
    finite = torch.isfinite(ref_lse)
    assert (lse[finite] - ref_lse[finite]).abs().max().item() <= 1e-3


def rand(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", dtype=dtype)


@pytest.mark.parametrize("num_splits", [3, 0])
def test_sm90_split_rejects_caller_metadata(num_splits):
    """Caller-built metadata carries per-sequence split counts; the SM90 kernel splits every row
    the same way, so an explicit split is rejected and the automatic choice stays unsplit."""
    torch.manual_seed(0)
    lens = [1, 1, 1]
    cu_q = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 4096, 8192, 12288], device="cuda", dtype=torch.int32)
    q, k, v = rand(3, 8, 128), rand(12288, 8, 128), rand(12288, 8, 128)
    varlen = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=1, max_seqlen_k=4096)
    metadata = get_scheduler_metadata(nheads=8, nheads_kv=8, headdim=128, num_splits=1, **varlen)
    if num_splits > 1:
        with pytest.raises(ValueError, match="caller-built scheduler_metadata"):
            _flash_attn_fwd(q, k, v, scheduler_metadata=metadata, num_splits=num_splits, **varlen)
        return
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, scheduler_metadata=metadata, num_splits=num_splits, return_lse=True, **varlen
        )[:2]
    assert sel["config"].num_splits == 1
    for i in range(len(lens)):
        ro, rl = reference(q[i : i + 1, None], k[None, 4096 * i : 4096 * (i + 1)],
                           v[None, 4096 * i : 4096 * (i + 1)])
        check(out[i : i + 1, None], lse[:, i : i + 1][None], ro, rl, torch.bfloat16)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "d,dv,h,hk,sq,sk,causal,num_splits,expected",
    [
        # auto, decode: the expected count follows the device SM count (16 and 33 on 132 SMs)
        (128, 128, 32, 8, 1, 8448, True, 0, None),
        (256, 256, 16, 4, 1, 8448, True, 0, None),
        (128, 128, 32, 8, 1, 8448, True, 3, 3),
        (64, 64, 8, 8, 77, 3000, False, 5, 5),
        # d != dv
        (192, 128, 16, 16, 1, 4096, True, 3, 3),
        (128, 64, 16, 4, 33, 4096, False, 4, 4),
    ],
)
def test_sm90_split_count_and_reference(dtype, d, dv, h, hk, sq, sk, causal, num_splits, expected):
    torch.manual_seed(0)
    q, k, v = rand(1, sq, h, d, dtype=dtype), rand(1, sk, hk, d, dtype=dtype), rand(1, sk, hk, dv, dtype=dtype)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(q, k, v, causal=causal, num_splits=num_splits, return_lse=True)[:2]
    if expected is None:
        # One decode token with pack_gqa puts each KV head's query heads in one M block.
        assert sq == 1 and sel["config"].pack_gqa
        n_blocks = math.ceil(sk / sel["config"].tile_n)
        expected = num_splits_heuristic(hk, sel["inputs"].num_sms, n_blocks, 128)
        assert expected > 1
    assert sel["config"].num_splits == expected
    check(out, lse, *reference(q, k, v, causal=causal), dtype)


@pytest.mark.parametrize("qhead_per_kvhead,sq", [(3, 50), (5, 129), (6, 1)])
def test_sm90_split_pack_gqa_non_dividing(qhead_per_kvhead, sq):
    """pack_gqa with a head ratio that does not divide tile_m (no TMA Q, ragged packed tail)."""
    torch.manual_seed(0)
    hk = 2
    q = rand(2, sq, hk * qhead_per_kvhead, 128)
    k, v = rand(2, 3000, hk, 128), rand(2, 3000, hk, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(q, k, v, causal=True, pack_gqa=True, num_splits=3, return_lse=True)[:2]
    assert sel["config"].num_splits == 3 and sel["config"].pack_gqa
    check(out, lse, *reference(q, k, v, causal=True), torch.bfloat16)


def test_sm90_split_varlen_q_dense_k():
    """Varlen Q (cu_seqlens_q) over a dense, batched K/V with seqused_k."""
    torch.manual_seed(0)
    lens_q, lens_k = [1, 7, 3], [4000, 17, 2500]
    b, sk, h, hk = 3, 4096, 16, 4
    cu_q = torch.tensor([0, 1, 8, 11], device="cuda", dtype=torch.int32)
    q = rand(11, h, 128)
    k, v = rand(b, sk, hk, 128), rand(b, sk, hk, 128)
    seqused_k = torch.tensor(lens_k, device="cuda", dtype=torch.int32)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, cu_seqlens_q=cu_q, max_seqlen_q=7, seqused_k=seqused_k, causal=True,
            num_splits=4, return_lse=True,
        )[:2]
    assert sel["config"].num_splits == 4
    for i in range(b):
        a, e = cu_q[i].item(), cu_q[i + 1].item()
        ro, rl = reference(q[None, a:e], k[i : i + 1, : lens_k[i]], v[i : i + 1, : lens_k[i]], causal=True)
        check(out[None, a:e], lse[:, a:e][None], ro, rl, torch.bfloat16)


@cute.jit
def _batch_bias_score(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
    # aux_tensors only. (aux_scalars work as cutlass numerics; a plain Python float fails to
    # compile on main, split or not.)
    batch_bias = aux_tensors[0]
    b_frag = cute.make_rmem_tensor(1, cutlass.Int32)
    b_frag.store(b_idx)
    bias_frag = cute.make_rmem_tensor(1, batch_bias.element_type)
    bias_frag[0] = batch_bias[b_frag[0]]
    return score * cute.full_like(score, cutlass.Float32(0.75)) + bias_frag.load().to(cutlass.Float32)


def test_sm90_split_score_mod_aux():
    torch.manual_seed(0)
    b, sq, sk, h = 2, 1, 6000, 8
    q, k, v = rand(b, sq, h, 128), rand(b, sk, h, 128), rand(b, sk, h, 128)
    bias = torch.tensor([0.5, -1.0], device="cuda", dtype=torch.float32)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, score_mod=_batch_bias_score, aux_tensors=[bias], num_splits=3, return_lse=True,
        )[:2]
    assert sel["config"].num_splits == 3
    check(out, lse, *reference(q, k, v, score_fn=lambda s: s * 0.75 + bias.view(b, 1, 1, 1)), torch.bfloat16)


@cute.jit
def _document_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    doc_id = aux_tensors[0]
    m_doc = utils.scalar_to_ssa(doc_id[batch[0], head[0], m_idx[0]], cutlass.Int32)
    n_doc = utils.scalar_to_ssa(doc_id[batch[0], head[0], n_idx[0]], cutlass.Int32)
    return m_doc == n_doc


def test_sm90_split_mask_mod_aux():
    torch.manual_seed(0)
    b, s, h = 2, 2048, 4
    q, k, v = rand(b, s, h, 128), rand(b, s, h, 128), rand(b, s, h, 128)
    doc = (torch.arange(s, device="cuda") // 300).int().view(1, 1, s).expand(b, h, s).contiguous()
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, mask_mod=_document_mask, aux_tensors=[doc], num_splits=3, return_lse=True,
        )[:2]
    assert sel["config"].num_splits == 3
    mask = doc[:, :, :, None] == doc[:, :, None, :]
    check(out, lse, *reference(q, k, v, mask=mask), torch.bfloat16)
