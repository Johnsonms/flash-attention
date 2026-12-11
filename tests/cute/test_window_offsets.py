"""End-to-end window contract of the forward API: None or -1 on a side is unbounded; any other value,
negative included, is an offset from the bottom-right-aligned diagonal, and a window may be empty.
Checked against an explicit FP32 reference for O and LSE, with and without a learnable sink."""
import itertools
import math
import os

import pytest
import torch

from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
# Two-pass CI: with FLASH_ATTENTION_FAKE_TENSOR=1 each test issues its kernels on fake tensors and
# returns before the checks, so the execution pass runs from the compile cache.
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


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


# (-1, 0) is the one control: it passes on main as well (causal, unchanged by the offset rule).
WINDOWS = [pytest.param((-1, 0), id="control-(-1, 0)"), (-1, -5), (None, -2), (7, -8), (3, -2),
           (-2, 5), (-5, -1)]


@pytest.mark.parametrize("sink", [False, True])
@pytest.mark.parametrize("window", WINDOWS, ids=str)
@pytest.mark.parametrize("sq,sk", [(128, 128), (64, 200)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_contract(window, sink, sq, sk):
    torch.manual_seed(0)
    b, h, d = 2, 4, 64
    q = torch.randn(b, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    learnable_sink = torch.randn(h, device="cuda", dtype=torch.bfloat16) if sink else None
    out, lse = flash_attn_func(q, k, v, window_size=window, learnable_sink=learnable_sink, return_lse=True)
    if is_fake_mode():
        return
    for bi in range(b):
        out_ref, lse_ref = _ref(q[bi], k[bi], v[bi], window, learnable_sink)
        _check(out[bi], lse[bi], out_ref, lse_ref)


@pytest.mark.parametrize("window", [(None, -(10**9)), (-(10**9), None), (2**31 - 1, -(2**31) + 1),
                                    (-(2**31) + 1, 2**31 - 1),
                                    (-95, None), (-96, None), (-97, None),
                                    (None, -159), (None, -160), (None, -161)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_extreme_offsets_are_clamped(window):
    """Sides far beyond the sequence lengths give the same result as the reference (no 32-bit wrap).
    The clamp bounds are left = -max_seqlen_q = -96 and right = -max_seqlen_k = -160: one step
    inside a bound leaves one key for one row, the bound itself and one step past it are empty."""
    torch.manual_seed(0)
    sq, sk, h, d = 96, 160, 2, 64
    q = torch.randn(1, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    out, lse = flash_attn_func(q, k, v, window_size=window, return_lse=True)
    if is_fake_mode():
        return
    out_ref, lse_ref = _ref(q[0], k[0], v[0], window, None)
    _check(out[0], lse[0], out_ref, lse_ref)


@pytest.mark.parametrize("window", [(None, -40), (-40, None), (None, -80), (-80, None),
                                    (None, -(10**9)), (-3, 10), (10, -3)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_varlen_short_sequences(window):
    """Varlen sequences shorter than the bounds the clamp uses (the forward clamps to the total
    capacity, 107 tokens here, not to max(lens) = 64). -40 is an offset inside some sequences;
    -80 lies between -max(lens) and -107, so it is not clamped but empties every sequence; -(10**9)
    is clamped. Each sequence must match its own reference."""
    torch.manual_seed(0)
    lens = [5, 64, 37, 1]
    h, d = 2, 64
    cu = torch.tensor([0, *itertools.accumulate(lens)], device="cuda", dtype=torch.int32)
    q = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(sum(lens), h, d, device="cuda", dtype=torch.bfloat16)
    out, lse = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lens),
                                      max_seqlen_k=max(lens), window_size=window, return_lse=True)
    if is_fake_mode():
        return
    for i in range(len(lens)):
        a, e = cu[i].item(), cu[i + 1].item()
        out_ref, lse_ref = _ref(q[a:e], k[a:e], v[a:e], window, None)
        _check(out[a:e], lse[:, a:e], out_ref, lse_ref)


def _ref_autograd(q, k, v, window, sink=None):
    """Differentiable reference for one sequence, q (sq, h, d), k / v (sk, h, d), float64, with an
    optional learnable sink (h,). An empty row gives O = 0 and zero gradients (no NaN)."""
    sq, sk, d = q.shape[0], k.shape[0], q.shape[-1]
    left, right = (None if w is None or w == -1 else w for w in window)
    s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(d)
    i = torch.arange(sq, device=q.device)[:, None] + sk - sq
    j = torch.arange(sk, device=q.device)[None, :]
    keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    if left is not None:
        keep &= j >= i - left
    if right is not None:
        keep &= j <= i + right
    s = s.masked_fill(~keep, float("-inf"))
    if sink is not None:
        s = torch.cat([s, sink[:, None, None].expand(-1, sq, 1)], -1)
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isinf(m), torch.zeros_like(m), m).detach()
    e = torch.exp(s - m)
    p = e / e.sum(-1, keepdim=True).clamp_min(1e-30)
    return torch.einsum("hqk,khd->qhd", p[..., :sk], v)


def _grads(fn, q, k, v, g):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out = fn(q, k, v)
    out = out[0] if isinstance(out, tuple) else out
    out.backward(g)
    return out.detach(), q.grad, k.grad, v.grad


BWD_WINDOWS = [(3, -2), (None, -2), (-5, None), (7, -8), (-2, -3), (-2, 5), (40, -20)]


@pytest.mark.parametrize("window", BWD_WINDOWS, ids=str)
@pytest.mark.parametrize("sq,sk", [(128, 128), (64, 200), (200, 64)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_backward(window, sq, sk):
    """dQ, dK, dV for offset and empty windows against an FP64 reference; all zero for an empty
    window."""
    torch.manual_seed(0)
    b, h, d = 1, 2, 64
    q = torch.randn(b, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, h, d, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(b, sq, h, d, device="cuda", dtype=torch.bfloat16)
    got = _grads(lambda q, k, v: flash_attn_func(q, k, v, window_size=window), q, k, v, g)
    if is_fake_mode():
        return
    ref = _grads(lambda q, k, v: _ref_autograd(q[0], k[0], v[0], window)[None],
                 *(t.double() for t in (q, k, v)), g.double())
    for name, a, r in zip(("O", "dQ", "dK", "dV"), got, ref):
        err = (a.double() - r).abs().max().item()
        assert err < 3e-2 * max(1.0, r.abs().max().item()), f"{name}: {err}"
    if window in ((7, -8), (-2, -3)):
        assert all(t.abs().max().item() == 0 for t in got)


@pytest.mark.skip(
    reason="vLLM fork: causal and the window compose with a mask_mod instead of being ignored "
    "(sparse MLA prefill passes causal=True with a mask_mod; R-SWA relies on the causal block "
    "skip); test_window_normalization.py::test_mask_mod_keeps_causal_window pins the fork rule"
)
@pytest.mark.parametrize("window", [(-2, -3), (3, -2), (5, 5)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_ignored_with_mask_mod_forward_and_backward(window):
    """With a mask_mod the window is not applied, in the forward and in the backward: O and the
    gradients equal the call without a window. (3, -2) and (5, 5) fail on main, whose backward
    applies the window; (-2, -3) passes on main (no offsets there) and guards the offset rule:
    a backward that applied it would give all-zero gradients."""
    if torch.cuda.get_device_capability()[0] == 12:
        pytest.skip("no mask_mod backward on SM120")
    from mask_mod_definitions import cute_causal_mask

    torch.manual_seed(0)
    b, s, h, d = 1, 128, 2, 64
    q, k, v, g = (torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16) for _ in range(4))
    base = _grads(lambda q, k, v: flash_attn_func(q, k, v, mask_mod=cute_causal_mask), q, k, v, g)
    got = _grads(
        lambda q, k, v: flash_attn_func(q, k, v, window_size=window, mask_mod=cute_causal_mask),
        q, k, v, g,
    )
    if is_fake_mode():
        return
    for name, a, r in zip(("O", "dQ", "dK", "dV"), got, base):
        # dQ accumulates with atomics, so compare with a tolerance; the failure this guards
        # against is a backward that applies the window (all-zero gradients for an empty one).
        err = (a.float() - r.float()).abs().max().item()
        assert err <= 1e-2 * max(1.0, r.float().abs().max().item()), f"{name}: {err}"
    assert all(t.abs().max().item() > 0 for t in got[1:])


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize(
    "window", [(None, -500), (-5, None), (3, -2), (7, -8), (40, -20), (None, -(10**9))], ids=str
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_decode_split_kv(window, num_splits):
    """Decode (seqlen_q = 1, long KV, GQA) through the varlen API, unsplit and with 3 KV splits."""
    if num_splits > 1 and torch.cuda.get_device_capability()[0] in (9, 12):
        # SM90: drop once SM90 SplitKV lands; SM120 only supports num_splits=1.
        pytest.skip("no SplitKV forward on SM90 / SM120")
    torch.manual_seed(0)
    b, sk, hq, hkv, d = 4, 3000, 8, 2, 64
    q = torch.randn(b, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b, sk, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, sk, hkv, d, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.arange(0, b + 1, device="cuda", dtype=torch.int32)
    used = torch.full((b,), sk, device="cuda", dtype=torch.int32)
    out, lse = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu_q, seqused_k=used, max_seqlen_q=1,
                                      max_seqlen_k=sk, window_size=window, num_splits=num_splits,
                                      return_lse=True)
    if is_fake_mode():
        return
    rep = hq // hkv
    for bi in range(b):
        out_ref, lse_ref = _ref(q[bi : bi + 1], k[bi].repeat_interleave(rep, 1),
                                v[bi].repeat_interleave(rep, 1), window, None)
        _check(out[bi : bi + 1], lse[bi : bi + 1] if lse.ndim == 3 else lse[:, bi : bi + 1],
               out_ref, lse_ref)


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("window", [(7, -8), (-2, -3), (None, -3000), (40, -20)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_sink_backward(window, num_splits):
    """Decode with a learnable sink, unsplit and with 3 KV splits: per sequence, O, dQ, dK, dV and
    dSink against an FP64 reference and LSE against the FP32 one. (7, -8), (-2, -3) and
    (None, -3000) (right = -longest K) are empty for every sequence, so all the mass goes to the
    sink: O = 0, LSE = sink, zero gradients."""
    if torch.cuda.get_device_capability()[0] == 12:
        pytest.skip("no learnable sink backward on SM120")
    if num_splits > 1 and torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("no SplitKV forward on SM90")
    torch.manual_seed(0)
    lens_k, hq, hkv, d = [3000, 1, 1500, 257], 8, 2, 64
    b = len(lens_k)
    cu_q = torch.arange(0, b + 1, device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *itertools.accumulate(lens_k)], device="cuda", dtype=torch.int32)
    q = torch.randn(b, hq, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lens_k), hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(sum(lens_k), hkv, d, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(b, hq, d, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(hq, device="cuda", dtype=torch.float32)
    q, k, v, sink = (t.requires_grad_(True) for t in (q, k, v, sink))
    out, lse = flash_attn_varlen_func(q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=1,
                                      max_seqlen_k=max(lens_k), window_size=window, num_splits=num_splits,
                                      learnable_sink=sink, return_lse=True)
    out.backward(g)
    if is_fake_mode():
        return
    rep = hq // hkv
    dsink_ref = torch.zeros(hq, device="cuda", dtype=torch.float64)
    for i in range(b):
        a, e = cu_k[i].item(), cu_k[i + 1].item()
        qi, ki, vi, si = (t.detach().double().requires_grad_(True) for t in (
            q[i : i + 1], k[a:e].repeat_interleave(rep, 1), v[a:e].repeat_interleave(rep, 1), sink))
        o_ref = _ref_autograd(qi, ki, vi, window, si)
        o_ref.backward(g[i : i + 1].double())
        _, lse_ref = _ref(q[i : i + 1].detach(), k[a:e].detach().repeat_interleave(rep, 1),
                          v[a:e].detach().repeat_interleave(rep, 1), window, sink.detach())
        lse_i = lse[i : i + 1] if lse.ndim == 3 else lse[:, i : i + 1]
        _check(out[i : i + 1].detach(), lse_i.detach(), o_ref.detach(), lse_ref)
        dk_ref, dv_ref = (t.grad.view(e - a, hkv, rep, d).sum(2) for t in (ki, vi))
        for name, x, r in (("dQ", q.grad[i : i + 1], qi.grad), ("dK", k.grad[a:e], dk_ref),
                           ("dV", v.grad[a:e], dv_ref)):
            err = (x.double() - r).abs().max().item()
            assert err < 3e-2 * max(1.0, r.abs().max().item()), f"seq {i} {name}: {err}"
        dsink_ref += si.grad
    err = (sink.grad.double() - dsink_ref).abs().max().item()
    assert err < 1e-2 * max(1.0, dsink_ref.abs().max().item()), f"dSink: {err}"
    if window != (40, -20):
        assert all(t.abs().max().item() == 0 for t in (out, q.grad, k.grad, v.grad))


@pytest.mark.parametrize("window", [(None, -3), (-4, None), (3, -2), (7, -8)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_varlen_sq_ne_sk(window):
    """Varlen with seqlen_q != seqlen_k per sequence (both ways), forward and backward."""
    torch.manual_seed(0)
    lens_q, lens_k = [17, 64, 40], [50, 23, 40]
    h, d = 2, 64
    cu_q, cu_k = (
        torch.tensor([0, *itertools.accumulate(n)], device="cuda", dtype=torch.int32)
        for n in (lens_q, lens_k)
    )
    q = torch.randn(sum(lens_q), h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(sum(lens_k), h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(sum(lens_k), h, d, device="cuda", dtype=torch.bfloat16)
    g = torch.randn(sum(lens_q), h, d, device="cuda", dtype=torch.bfloat16)
    got = _grads(lambda q, k, v: flash_attn_varlen_func(
        q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max(lens_q),
        max_seqlen_k=max(lens_k), window_size=window), q, k, v, g)
    if is_fake_mode():
        return
    for i in range(len(lens_q)):
        aq, eq, ak, ek = cu_q[i].item(), cu_q[i + 1].item(), cu_k[i].item(), cu_k[i + 1].item()
        ref = _grads(lambda q, k, v: _ref_autograd(q, k, v, window),
                     q[aq:eq].double(), k[ak:ek].double(), v[ak:ek].double(), g[aq:eq].double())
        for name, a, r in zip(("O", "dQ", "dK", "dV"), (got[0][aq:eq], got[1][aq:eq], got[2][ak:ek],
                                                       got[3][ak:ek]), ref):
            err = (a.double() - r).abs().max().item()
            assert err < 3e-2 * max(1.0, r.abs().max().item()), f"seq {i} {name}: {err}"


@pytest.mark.parametrize(
    "window", [(3, -2), (2, -2), (4, -2), (3, -3), (None, -2)], ids=str
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_one_key_shift(window):
    """Deterministic: q = 0 gives uniform attention over the window, and V holds the key index, so
    O is the mean index of the keys in the window. A window one key wider or narrower moves O by
    0.5 in every row whose window is not cut by the sequence edge; rows without keys give 0."""
    sq = sk = 64
    h, d = 1, 64
    q = torch.zeros(1, sq, h, d, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros(1, sk, h, d, device="cuda", dtype=torch.bfloat16)
    v[0, :, 0, 0] = torch.arange(sk, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v, window_size=window)
    if is_fake_mode():
        return
    out = (out[0] if isinstance(out, tuple) else out)[0, :, 0, 0].float()
    left, right = (None if w is None or w == -1 else w for w in window)
    for i in range(sq):
        lo = 0 if left is None else max(0, i - left)
        hi = sk - 1 if right is None else min(sk - 1, i + right)
        want = (lo + hi) / 2 if lo <= hi else 0.0
        assert abs(out[i].item() - want) <= 0.0625, (i, out[i].item(), want)


@pytest.mark.parametrize("window", [(None, -500), (3, -2), (7, -8), (40, -20)], ids=str)
@pytest.mark.parametrize("sq", [1, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_offsets_paged_kv(window, sq):
    """Paged KV (page size 128, pages shuffled), decode and a 64-token chunk."""
    torch.manual_seed(0)
    b, sk, hq, hkv, d, ps = 2, 1000, 4, 2, 64, 128
    npg = (sk + ps - 1) // ps
    k = torch.randn(b, npg * ps, hkv, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(b, npg * ps, hkv, d, device="cuda", dtype=torch.bfloat16)
    page_table = torch.randperm(b * npg, device="cuda").to(torch.int32).view(b, npg)
    k_pages, v_pages = (torch.empty(b * npg, ps, hkv, d, device="cuda", dtype=torch.bfloat16)
                        for _ in range(2))
    k_pages[page_table.flatten().long()] = k.view(b * npg, ps, hkv, d)
    v_pages[page_table.flatten().long()] = v.view(b * npg, ps, hkv, d)
    q = torch.randn(b * sq, hq, d, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.arange(0, b + 1, device="cuda", dtype=torch.int32) * sq
    used = torch.full((b,), sk, device="cuda", dtype=torch.int32)
    out, lse = flash_attn_varlen_func(q, k_pages, v_pages, cu_seqlens_q=cu_q, seqused_k=used,
                                      page_table=page_table, max_seqlen_q=sq, max_seqlen_k=sk,
                                      window_size=window, return_lse=True)
    if is_fake_mode():
        return
    rep = hq // hkv
    for bi in range(b):
        a, e = bi * sq, (bi + 1) * sq
        out_ref, lse_ref = _ref(q[a:e], k[bi, :sk].repeat_interleave(rep, 1),
                                v[bi, :sk].repeat_interleave(rep, 1), window, None)
        _check(out[a:e], lse[:, a:e], out_ref, lse_ref)


@pytest.mark.parametrize("sq,sk", [(16, 16), (0, 16), (16, 0)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_causal_with_negative_left_offset_raises(sq, sk):
    """FA2/FA3 callers mean "unbounded" by any negative side; with causal=True such a left side
    would empty every row, so it is an error rather than silent zeros, also for empty inputs."""
    q = torch.randn(1, sq, 1, 64, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, sk, 1, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not accept window_size_left < -1"):
        flash_attn_func(q, k, k, causal=True, window_size=(-2, None))


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_causal_with_negative_left_offset_raises_varlen():
    q = torch.randn(16, 1, 64, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor([0, 5, 16], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="does not accept window_size_left < -1"):
        flash_attn_varlen_func(q, q, q, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=11,
                               max_seqlen_k=11, causal=True, window_size=(-2, None))


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_causal_with_negative_left_offset_raises_with_mask_mod():
    """A mask_mod makes the window irrelevant, but the API rule is the same: causal=True with a
    left side below -1 is an error."""
    from mask_mod_definitions import cute_causal_mask

    q = torch.randn(1, 16, 1, 64, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="does not accept window_size_left < -1"):
        flash_attn_func(q, q, q, causal=True, window_size=(-2, None), mask_mod=cute_causal_mask)
