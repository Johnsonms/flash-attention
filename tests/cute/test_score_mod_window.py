"""score_mod_window: a promise that score_mod is the identity outside a window, so a kernel may
skip it on K/V blocks entirely outside. Exercised with a banded relative bias."""

import math

import pytest
import torch

import cutlass.cute as cute
from cutlass.cute import Float32

from flash_attn.cute.interface import _flash_attn_fwd

# The SM90 and SM100 / SM103 standard forwards use score_mod_window.
USES_WINDOW = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)


def banded_rel_bias(extent, banded=True):
    """Adds bias[b, q, h, q_pos - k_pos] for 0 <= q_pos - k_pos < extent (q_pos bottom-right
    aligned). banded=False adds the clamped entry everywhere: a broken promise."""

    @cute.jit
    def score_mod(scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        rel = (q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)) - kv_idx
        rel_0 = rel[0]
        rel_idx = rel_0 if rel_0 >= 0 else 0
        rel_idx = rel_idx if rel_idx < extent else (extent - 1)
        bias = aux_tensors[0][b_idx[0], q_idx[0], h_idx[0], rel_idx]
        if banded:
            bias = Float32(bias) if rel_0 == rel_idx else Float32(0.0)
        return scores + Float32(bias)

    return score_mod


def make_inputs(batch, seqlen_q, seqlen_k, heads, heads_kv, dim, extent, seed=0):
    torch.manual_seed(seed)
    q = torch.randn(batch, seqlen_q, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen_k, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, seqlen_k, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(batch, seqlen_q, heads, extent, device="cuda", dtype=torch.float32)
    return q, k, v, bias


def reference(q, k, v, bias, causal):
    batch, seqlen_q, heads, dim = q.shape
    seqlen_k, heads_kv = k.shape[1], k.shape[2]
    extent = bias.shape[-1]
    group = heads // heads_kv
    kf = k.float().repeat_interleave(group, dim=2)
    vf = v.float().repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", q.float(), kf) / math.sqrt(dim)
    rel = (torch.arange(seqlen_q, device="cuda")[:, None] + seqlen_k - seqlen_q) - torch.arange(
        seqlen_k, device="cuda"
    )[None, :]
    in_band = (rel >= 0) & (rel < extent)
    gathered = torch.gather(
        bias.permute(0, 2, 1, 3), 3, rel.clamp(0, extent - 1)[None, None].expand(batch, heads, -1, -1)
    )
    scores = scores + torch.where(in_band, gathered, 0.0)
    if causal:
        scores.masked_fill_(rel < 0, -torch.inf)
    return torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), vf)


def run(q, k, v, bias, causal, score_mod, window):
    out, lse = _flash_attn_fwd(
        q,
        k,
        v,
        causal=causal,
        score_mod=score_mod,
        aux_tensors=[bias],
        return_lse=True,
        score_mod_window=window,
    )[:2]
    return out, lse


@pytest.mark.skipif(not USES_WINDOW, reason="only the SM90 and SM100 forwards use score_mod_window")
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("extent", [64, 512])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k", [(1024, 1024), (512, 4096), (300, 2500), (1, 4096), (4, 3000)]
)
def test_score_mod_window_matches_full_score_mod(seqlen_q, seqlen_k, extent, causal):
    """Skipping score_mod outside the window changes no bit of the output or the LSE."""
    q, k, v, bias = make_inputs(2, seqlen_q, seqlen_k, 8, 2, 128, extent)
    score_mod = banded_rel_bias(extent)
    out, lse = run(q, k, v, bias, causal, score_mod, None)
    out_w, lse_w = run(q, k, v, bias, causal, score_mod, (extent - 1, 0))
    assert torch.equal(out, out_w)
    assert torch.equal(lse, lse_w)
    if seqlen_q * seqlen_k <= 1024 * 4096:
        torch.testing.assert_close(out_w.float(), reference(q, k, v, bias, causal), atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not USES_WINDOW, reason="only the SM90 and SM100 forwards use score_mod_window")
def test_score_mod_window_skips_blocks():
    """A score_mod that breaks the promise shows the skip: blocks outside the window lose it."""
    extent = 64
    q, k, v, bias = make_inputs(1, 512, 4096, 8, 2, 128, extent)
    score_mod = banded_rel_bias(extent, banded=False)
    out, _ = run(q, k, v, bias, True, score_mod, None)
    out_w, _ = run(q, k, v, bias, True, score_mod, (extent - 1, 0))
    assert not torch.equal(out, out_w)


@pytest.mark.skipif(not USES_WINDOW, reason="only the SM90 and SM100 forwards use score_mod_window")
def test_score_mod_window_unbounded_sides():
    """(None, None) is the whole row: same output as no window."""
    q, k, v, bias = make_inputs(1, 256, 1024, 8, 2, 128, 64)
    score_mod = banded_rel_bias(64, banded=False)
    out, _ = run(q, k, v, bias, True, score_mod, None)
    out_w, _ = run(q, k, v, bias, True, score_mod, (None, None))
    assert torch.equal(out, out_w)


@pytest.mark.parametrize(
    "score_mod,window,match",
    [
        (None, (63, 0), "requires a score_mod"),
        (banded_rel_bias(64), (63,), r"\(left, right\)"),
        (banded_rel_bias(64), (63.0, 0), r"\(left, right\)"),
    ],
)
def test_score_mod_window_rejects_bad_arguments(score_mod, window, match):
    q, k, v, bias = make_inputs(1, 16, 16, 8, 2, 128, 64)
    with pytest.raises(ValueError, match=match):
        _flash_attn_fwd(
            q, k, v, causal=True, score_mod=score_mod, aux_tensors=[bias], score_mod_window=window
        )


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the staged relative bias is an SM100 forward prototype",
)
@pytest.mark.parametrize("window", [None, 511])
def test_staged_rel_bias_matches_score_mod(window):
    """Prototype: the shared-memory staged relative bias gives the score_mod's bits."""
    torch.manual_seed(0)
    extent, heads, heads_kv, dim, lengths = 1024, 48, 8, 128, (2048, 700, 1500)
    cu_seqlens = torch.tensor((0,) + lengths, device="cuda").cumsum(0).int()
    total = int(cu_seqlens[-1])
    q = torch.randn(total, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(total, heads, extent, device="cuda", dtype=torch.bfloat16)

    @cute.jit
    def varlen_rel_bias(scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        rel = (q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)) - kv_idx
        rel_0 = rel[0]
        rel_idx = rel_0 if rel_0 >= 0 else 0
        rel_idx = rel_idx if rel_idx < extent else (extent - 1)
        value = aux_tensors[0][(seqlen_info.offset_q + q_idx)[0], h_idx[0], rel_idx]
        return scores + (Float32(value) if rel_0 == rel_idx else Float32(0.0))

    def run(**kwargs):
        return _flash_attn_fwd(
            q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max(lengths), max_seqlen_k=max(lengths), causal=True,
            window_size_left=window, window_size_right=0 if window is not None else None,
            pack_gqa=False, score_mod=varlen_rel_bias, aux_tensors=[bias], return_lse=True,
            **kwargs,
        )[:2]

    out, lse = run()
    for kwargs in (dict(_staged_aux_band=(0, extent)),
                   dict(_staged_aux_band=(0, extent), score_mod_window=(extent - 1, 0))):
        out_s, lse_s = run(**kwargs)
        assert torch.equal(out, out_s)
        assert torch.equal(lse, lse_s)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="the staged aux band is an SM100 forward prototype",
)
def test_staged_aux_band_any_score_mod():
    """Prototype: a score_mod that uses the clamped band value non-additively keeps its bits."""
    torch.manual_seed(1)
    extent, heads, heads_kv, dim, lengths = 256, 16, 4, 128, (1000, 333, 1537)
    cu_seqlens = torch.tensor((0,) + lengths, device="cuda").cumsum(0).int()
    total = int(cu_seqlens[-1])
    q = torch.randn(total, heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    gate = torch.rand(total, heads, extent, device="cuda", dtype=torch.bfloat16)

    @cute.jit
    def clamped_gate(scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        # Beyond the band the last value holds (a T5-style clamp), so no score is left unmodified.
        rel = (q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)) - kv_idx
        rel_0 = rel[0]
        rel_idx = rel_0 if rel_0 >= 0 else 0
        rel_idx = rel_idx if rel_idx < extent else (extent - 1)
        g = Float32(aux_tensors[0][(seqlen_info.offset_q + q_idx)[0], h_idx[0], rel_idx])
        return scores * g - g

    def run(**kwargs):
        return _flash_attn_fwd(
            q, k, v, cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max(lengths), max_seqlen_k=max(lengths), causal=True, pack_gqa=False,
            score_mod=clamped_gate, aux_tensors=[gate], return_lse=True, **kwargs,
        )[:2]

    out, lse = run()
    out_s, lse_s = run(_staged_aux_band=(0, extent))
    assert torch.equal(out, out_s)
    assert torch.equal(lse, lse_s)
