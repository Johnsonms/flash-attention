"""A mask_mod's __kv_bounds__ lets the forward skip KV blocks it masks entirely."""

import os

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from flash_attn.cute.interface import flash_attn_varlen_func
from flash_attn.cute.utils import hash_callable, scalar_to_ssa, ssa_to_scalar

HAS_KV_BOUNDS = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (
    9,
    10,
)
# The GPU tests read data while building inputs, so they do not support the FakeTensorMode
# compile pass; they compile in the execution pass instead.
USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0")) == 1
needs_kv_bounds = pytest.mark.skipif(
    not HAS_KV_BOUNDS or USE_FAKE_TENSOR,
    reason="__kv_bounds__ is used by the SM90 and SM100 forward; needs real tensors",
)
WINDOW = 1024


def make_prefix_window_mask(with_bounds: bool, record_visits: bool = False):
    """Causal sliding window, plus bidirectional attention inside per-token ranges.

    aux_tensors[0][t] = (start, end) of the range holding packed query token t, or
    (-1, -1). Ranges extend past the diagonal and behind the window, so a causal or
    local window would clip them: the mask needs causal=False, which visits every
    KV block unless __kv_bounds__ narrows them.
    """

    @cute.jit
    def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        ranges = aux_tensors[0]
        q_abs = q_idx + scalar_to_ssa(
            seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32
        )
        row = seqlen_info.offset_q + cutlass.min(
            ssa_to_scalar(q_idx), seqlen_info.seqlen_q - Int32(1)
        )
        if cutlass.const_expr(record_visits):
            if head[0] == 0 and q_idx[0] < seqlen_info.seqlen_q:
                visits = aux_tensors[1]
                visits[row, kv_idx[0] // 128] = Int32(1)
        r_start = scalar_to_ssa(ranges[row, 0], Int32)
        r_end = scalar_to_ssa(ranges[row, 1], Int32)
        keep = (kv_idx <= q_abs) & (
            q_abs - kv_idx < scalar_to_ssa(Int32(WINDOW), Int32)
        )
        return keep | ((kv_idx >= r_start) & (kv_idx <= r_end))

    @cute.jit
    def kv_bounds(q_idx_min, q_idx_max, seqlen_info, aux_tensors):
        # Ranges are ordered and disjoint: the first row's range starts lowest and the
        # last row's ends highest.
        ranges = aux_tensors[0]
        ctx = seqlen_info.seqlen_k - seqlen_info.seqlen_q
        lo = q_idx_min + ctx - Int32(WINDOW - 1)
        hi = q_idx_max + ctx
        start = ranges[seqlen_info.offset_q + q_idx_min, 0]
        if start >= 0:
            lo = cutlass.min(lo, start)
        hi = cutlass.max(hi, ranges[seqlen_info.offset_q + q_idx_max - 1, 1] + 1)
        return lo, hi

    mask_mod.__vec_size__ = 1
    if with_bounds:
        mask_mod.__kv_bounds__ = kv_bounds
    return mask_mod


def make_inputs(seqs, heads_q=16, heads_kv=8, d=256, page=64):
    """seqs: list of (seqlen_q, seqlen_k, [(start, end) ranges, absolute, inclusive])."""
    torch.manual_seed(0)
    dev = "cuda"
    cu_q = torch.tensor([0] + [s[0] for s in seqs], device=dev).cumsum(0).int()
    seqused_k = torch.tensor([s[1] for s in seqs], device=dev, dtype=torch.int32)
    pages_per_seq = max((s[1] + page - 1) // page for s in seqs)
    num_pages = len(seqs) * pages_per_seq + 3
    page_table = torch.randperm(num_pages, device=dev)[: len(seqs) * pages_per_seq]
    page_table = page_table.view(len(seqs), pages_per_seq).int()
    k = torch.randn(num_pages, page, heads_kv, d, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(cu_q[-1].item(), heads_q, d, device=dev, dtype=torch.bfloat16)
    ranges = torch.full((q.shape[0], 2), -1, device=dev, dtype=torch.int32)
    for b, (sq, sk, spans) in enumerate(seqs):
        for start, end in spans:
            for pos in range(max(start, sk - sq), min(end + 1, sk)):
                ranges[cu_q[b].item() + pos - (sk - sq)] = torch.tensor([start, end])
    kwargs = dict(
        cu_seqlens_q=cu_q,
        max_seqlen_q=max(s[0] for s in seqs),
        seqused_k=seqused_k,
        page_table=page_table,
    )
    return q, k, v, ranges, kwargs


@needs_kv_bounds
def test_kv_bounds_skips_blocks():
    # One long prompt, image early: most KV blocks fall outside the window.
    q, k, v, ranges, kwargs = make_inputs([(4096, 4096, [(300, 555)])])
    num_kv_blocks = (4096 + 127) // 128
    visited = {}
    for with_bounds in (False, True):
        visits = torch.zeros(
            q.shape[0], num_kv_blocks, device=q.device, dtype=torch.int32
        )
        flash_attn_varlen_func(
            q,
            k,
            v,
            mask_mod=make_prefix_window_mask(with_bounds, record_visits=True),
            aux_tensors=[ranges, visits],
            **kwargs,
        )
        visited[with_bounds] = visits
    # Unbounded, every row visits every KV block; bounded, rows past the window and
    # the image visit at most (window + 2 tiles) / 128 blocks.
    assert visited[False].sum(1).min().item() == num_kv_blocks
    assert visited[True][2048:].sum(1).max().item() <= (WINDOW + 2 * 128) // 128 + 1
    # A skipped block is one the mask removes entirely.
    rows = torch.arange(q.shape[0], device=q.device)[:, None]
    block_start = torch.arange(num_kv_blocks, device=q.device)[None] * 128
    in_window = (block_start <= rows) & (rows - (block_start + 127) < WINDOW)
    in_range = (block_start <= ranges[:, 1:]) & (block_start + 127 >= ranges[:, :1])
    assert not ((in_window | in_range) & (visited[True] == 0)).any()


@needs_kv_bounds
def test_kv_bounds_matches_unbounded():
    # An image straddling the window edge, a chunk with cached context (seqlen_q < seqlen_k),
    # a one-row sequence: skipping blocks does not change the result.
    seqs = [
        (2300, 2300, [(1000, 1255)]),
        (600, 3000, [(2000, 2255), (2500, 2755)]),
        (1, 1200, [(1000, 1255)]),
    ]
    q, k, v, ranges, kwargs = make_inputs(seqs)
    bounded, unbounded = (
        flash_attn_varlen_func(
            q,
            k,
            v,
            mask_mod=make_prefix_window_mask(with_bounds),
            aux_tensors=[ranges],
            return_lse=True,
            **kwargs,
        )
        for with_bounds in (True, False)
    )
    torch.testing.assert_close(bounded[0], unbounded[0], atol=0, rtol=0)  # output
    torch.testing.assert_close(bounded[1], unbounded[1], atol=0, rtol=0)  # LSE


def make_empty_rows_mask(cut: int, with_bounds: bool, inverted: bool = False):
    """Causal, and query rows before `cut` keep no key at all. Tiles whose rows all lie before
    `cut` get the empty bound (0, 0), or the inverted bound (512, 0) if inverted."""

    @cute.jit
    def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        q_abs = q_idx + scalar_to_ssa(
            seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32
        )
        return (q_idx >= scalar_to_ssa(Int32(cut), Int32)) & (kv_idx <= q_abs)

    @cute.jit
    def kv_bounds(q_idx_min, q_idx_max, seqlen_info, aux_tensors):
        lo = Int32(0)
        hi = q_idx_max + seqlen_info.seqlen_k - seqlen_info.seqlen_q
        if q_idx_max <= Int32(cut):
            hi = Int32(0)
            if cutlass.const_expr(inverted):
                lo = Int32(512)
        return lo, hi

    mask_mod.__vec_size__ = 1
    if with_bounds:
        mask_mod.__kv_bounds__ = kv_bounds
    return mask_mod


@needs_kv_bounds
@pytest.mark.parametrize(
    "page,num_splits,inverted",
    [(64, 1, False), (128, 1, True), (None, 1, False), (None, 3, True)],
)
def test_empty_kv_bounds(page, num_splits, inverted):
    # (0, 0) (or an inverted range) for whole tiles: the output and LSE equal the unbounded
    # mask's (rows before the cut: output 0, LSE -inf), paged and not.
    # num_splits=1 compares bit for bit. With splits, bounds that drop blocks change which
    # blocks each split gets (and with that the combine's summation order), so the kept rows
    # match to rounding only; the empty rows are still exact.
    if num_splits > 1 and torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("SM90 has no SplitKV forward")
    torch.manual_seed(0)
    dev, heads_q, heads_kv, d, cut = "cuda", 16, 8, 128, 300
    seqlen_q, seqlen_k = [1024, 700], [1024, 1500]
    cu_q = torch.tensor([0] + seqlen_q, device=dev).cumsum(0).int()
    q = torch.randn(cu_q[-1].item(), heads_q, d, device=dev, dtype=torch.bfloat16)
    kv_args = dict(cu_seqlens_q=cu_q, max_seqlen_q=max(seqlen_q), num_splits=num_splits)
    if page is None:
        cu_k = torch.tensor([0] + seqlen_k, device=dev).cumsum(0).int()
        k = torch.randn(cu_k[-1].item(), heads_kv, d, device=dev, dtype=torch.bfloat16)
        kv_args.update(cu_seqlens_k=cu_k, max_seqlen_k=max(seqlen_k))
    else:
        pages_per_seq = (max(seqlen_k) + page - 1) // page
        num_pages = len(seqlen_k) * pages_per_seq
        page_table = torch.randperm(num_pages, device=dev).view(len(seqlen_k), -1).int()
        k = torch.randn(num_pages, page, heads_kv, d, device=dev, dtype=torch.bfloat16)
        kv_args.update(
            seqused_k=torch.tensor(seqlen_k, device=dev, dtype=torch.int32),
            page_table=page_table,
        )
    v = torch.randn_like(k)
    out, lse = flash_attn_varlen_func(
        q,
        k,
        v,
        mask_mod=make_empty_rows_mask(cut, True, inverted),
        return_lse=True,
        **kv_args,
    )
    out_ref, lse_ref = flash_attn_varlen_func(
        q, k, v, mask_mod=make_empty_rows_mask(cut, False), return_lse=True, **kv_args
    )
    tol = dict(atol=0, rtol=0) if num_splits == 1 else dict(atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out, out_ref, **tol)
    torch.testing.assert_close(lse, lse_ref, **tol)
    if num_splits > 1:
        # Unsplit references: bounded and unbounded agree bit for bit, the split run to rounding.
        kv_args["num_splits"] = 1
        unsplit, unsplit_unbounded = (
            flash_attn_varlen_func(
                q,
                k,
                v,
                mask_mod=make_empty_rows_mask(cut, with_bounds, inverted),
                **kv_args,
            )[0]
            for with_bounds in (True, False)
        )
        torch.testing.assert_close(unsplit, unsplit_unbounded, atol=0, rtol=0)
        torch.testing.assert_close(out, unsplit, **tol)
    for b in range(len(seqlen_q)):
        rows = slice(cu_q[b].item(), cu_q[b].item() + cut)
        assert (out[rows] == 0).all()
        # varlen LSE is (heads, total_q) or (total_q, heads), depending on the kernel
        lse_rows = lse[:, rows] if lse.shape[-1] == q.shape[0] else lse[rows]
        assert torch.isneginf(lse_rows).all()
    assert torch.isfinite(out).all()


def test_kv_bounds_in_compile_key():
    # A kernel compiled without the bounds, or with other bounds, must not be reused.
    plain = hash_callable(make_prefix_window_mask(False), set_cute_hash=False)
    # Without bounds the key is the one built from __vec_size__ alone, as before.
    assert plain == hash_callable(
        make_prefix_window_mask(False), ("__vec_size__",), set_cute_hash=False
    )
    bounded = hash_callable(make_prefix_window_mask(True), set_cute_hash=False)
    other = make_prefix_window_mask(False)
    other.__kv_bounds__ = make_empty_rows_mask(300, True).__kv_bounds__
    assert len({plain, bounded, hash_callable(other, set_cute_hash=False)}) == 3
    assert bounded == hash_callable(make_prefix_window_mask(True), set_cute_hash=False)
