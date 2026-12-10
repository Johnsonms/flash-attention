"""End-to-end window contract of the forward API: None or -1 on a side is unbounded; any other value,
negative included, is an offset from the bottom-right-aligned diagonal, and a window may be empty.
Checked against an explicit FP32 reference for O and LSE, with and without a learnable sink."""
import math

import pytest
import torch

from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _ref(q, k, v, window, sink):
    """q (sq, h, d), k / v (sk, h, d); window sides literal, with None or -1 unbounded."""
    sq, sk, d = q.shape[0], k.shape[0], q.shape[-1]
    left, right = (None if w is None or w == -1 else w for w in window)
    s = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / math.sqrt(d)
    i = torch.arange(sq, device=q.device)[:, None] + sk - sq
    j = torch.arange(sk, device=q.device)[None, :]
    keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left is not None:
        keep &= j >= i - left
    if right is not None:
        keep &= j <= i + right
    s = s.masked_fill(~keep, float("-inf"))
    logits = s if sink is None else torch.cat([s, sink.float()[:, None, None].expand(-1, sq, 1)], -1)
    lse = torch.logsumexp(logits, -1)  # (h, sq); -inf for an empty row without a sink
    p = torch.exp(s - torch.where(torch.isinf(lse), torch.zeros_like(lse), lse)[..., None])
    out = torch.einsum("hqk,khd->qhd", p.nan_to_num(0.0), v.float())
    return out, lse


def _check(out, lse, out_ref, lse_ref):
    assert (out.float() - out_ref).abs().max().item() < 2e-2
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isneginf(lse), torch.isneginf(lse_ref))
    assert (lse[finite] - lse_ref[finite]).abs().max().item() < 1e-2 if finite.any() else True


WINDOWS = [(-1, -1), (-1, 0), (-1, -5), (3, -1), (None, -2), (7, -8), (3, -2), (-2, 5), (-5, -1)]


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("window", WINDOWS, ids=str)
@pytest.mark.parametrize("sq,sk", [(128, 128), (64, 200)])
def test_window_contract(window, sink, sq, sk):
    torch.manual_seed(0)
    b, h, d = 2, 4, 64
    q = torch.randn(b, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    learnable_sink = torch.randn(h, device="cuda", dtype=torch.bfloat16) if sink else None
    out, lse = flash_attn_func(q, k, v, window_size=window, learnable_sink=learnable_sink, return_lse=True)
    for bi in range(b):
        out_ref, lse_ref = _ref(q[bi], k[bi], v[bi], window, learnable_sink)
        _check(out[bi], lse[bi], out_ref, lse_ref)


@pytest.mark.parametrize("window", [(None, -(10**9)), (-(10**9), None), (2**31 - 1, -(2**31) + 1),
                                    (-(2**31) + 1, 2**31 - 1), (10**9, 10**9)], ids=str)
def test_window_extreme_offsets_are_clamped(window):
    """Sides far beyond the sequence lengths give the same result as the reference (no 32-bit wrap)."""
    torch.manual_seed(0)
    sq, sk, h, d = 96, 160, 2, 64
    q = torch.randn(1, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    out, lse = flash_attn_func(q, k, v, window_size=window, return_lse=True)
    out_ref, lse_ref = _ref(q[0], k[0], v[0], window, None)
    _check(out[0], lse[0], out_ref, lse_ref)


@pytest.mark.parametrize("window", [(None, -40), (-40, None), (None, -80), (-80, None),
                                    (None, -(10**9)), (-3, 10), (10, -3)], ids=str)
def test_window_offsets_varlen_short_sequences(window):
    """Varlen sequences shorter than the bounds the clamp uses (the forward clamps to the total
    capacity, 107 tokens here, not to max(lens) = 64). -40 is an offset inside some sequences;
    -80 lies between -max(lens) and -107, so it is not clamped but empties every sequence; -(10**9)
    is clamped. Each sequence must match its own reference."""
    torch.manual_seed(0)
    lens = [5, 64, 37, 1]
    h, d = 2, 64
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device="cuda", dtype=torch.int32)
    q = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    out, lse = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lens),
                                      max_seqlen_k=max(lens), window_size=window, return_lse=True)
    for i in range(len(lens)):
        a, e = cu[i].item(), cu[i + 1].item()
        out_ref, lse_ref = _ref(q[a:e], k[a:e], v[a:e], window, None)
        _check(out[a:e], lse[:, a:e], out_ref, lse_ref)
