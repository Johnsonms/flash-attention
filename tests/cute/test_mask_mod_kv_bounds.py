"""A mask_mod's __kv_bounds__ lets the forward skip KV blocks it masks entirely."""

import os

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.interface import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute.utils import hash_callable, scalar_to_ssa, ssa_to_scalar

HAS_KV_BOUNDS = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)
# The GPU tests check data while building inputs, so they do not support the FakeTensorMode
# compile pass; they compile in the execution pass instead.
USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0")) == 1
needs_kv_bounds = pytest.mark.skipif(
    not HAS_KV_BOUNDS or USE_FAKE_TENSOR,
    reason="__kv_bounds__ is used by the SM90 and SM100 forward; needs real tensors",
)


def make_prefix_window_mask(window: int, with_bounds: bool, record_visits: bool = False):
    """Causal sliding window, plus bidirectional attention inside per-token ranges.

    aux_tensors[0][t] = (start, end) of the range holding packed query token t, or
    (-1, -1). Ranges extend past the diagonal and behind the window, so a causal or
    local window would clip them: the mask needs causal=False, which visits every
    KV block unless __kv_bounds__ narrows them.
    """

    @cute.jit
    def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        ranges = aux_tensors[0]
        q_abs = q_idx + scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
        row = seqlen_info.offset_q + cutlass.min(
            ssa_to_scalar(q_idx), seqlen_info.seqlen_q - Int32(1)
        )
        if cutlass.const_expr(record_visits):
            if head[0] == 0 and q_idx[0] < seqlen_info.seqlen_q:
                visits = aux_tensors[1]
                visits[row, kv_idx[0] // 128] = Int32(1)
        r_start = scalar_to_ssa(ranges[row, 0], Int32)
        r_end = scalar_to_ssa(ranges[row, 1], Int32)
        keep = (kv_idx <= q_abs) & (q_abs - kv_idx < scalar_to_ssa(Int32(window), Int32))
        return keep | ((kv_idx >= r_start) & (kv_idx <= r_end))

    @cute.jit
    def kv_bounds(q_idx_min, q_idx_max, seqlen_info, aux_tensors):
        # Ranges are ordered and disjoint: the first row's range starts lowest and the
        # last row's ends highest.
        ranges = aux_tensors[0]
        ctx = seqlen_info.seqlen_k - seqlen_info.seqlen_q
        lo = q_idx_min + ctx - Int32(window - 1)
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


def reference(q, k_cache, v_cache, page_table, cu_q, seqused_k, ranges, window):
    out = torch.empty_like(q, dtype=torch.float32)
    heads_q, heads_kv = q.shape[1], k_cache.shape[2]
    page = k_cache.shape[1]
    for b in range(len(seqused_k)):
        q0, q1, sk = cu_q[b].item(), cu_q[b + 1].item(), seqused_k[b].item()
        sq = q1 - q0
        pages = page_table[b, : (sk + page - 1) // page].long()
        kb = k_cache[pages].flatten(0, 1)[:sk].repeat_interleave(heads_q // heads_kv, 1)
        vb = v_cache[pages].flatten(0, 1)[:sk].repeat_interleave(heads_q // heads_kv, 1)
        qpos = torch.arange(sq, device=q.device)[:, None] + sk - sq
        kpos = torch.arange(sk, device=q.device)[None, :]
        r = ranges[q0:q1].long()
        keep = (kpos <= qpos) & (qpos - kpos < window)
        keep |= (kpos >= r[:, :1]) & (kpos <= r[:, 1:])
        s = torch.einsum("qhd,khd->hqk", q[q0:q1].float(), kb.float()) * q.shape[-1] ** -0.5
        p = torch.softmax(s.masked_fill(~keep[None], -torch.inf), -1)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", p, vb.float())
    return out


def make_inputs(seqs, heads_q=16, heads_kv=8, d=256, page=64, window=1024):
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
    return q, k, v, page_table, cu_q, seqused_k, ranges, window


CASES = [
    # one long prompt, image early: most KV blocks fall outside the window
    [(4096, 4096, [(300, 555)])],
    # image straddling the window edge, a chunk with cached context, short rows
    [(2300, 2300, [(1000, 1255)]), (600, 3000, [(2000, 2255), (2500, 2755)]), (1, 1200, [(1000, 1255)])],
    # adjacent images and a sequence without one
    [(1500, 1500, [(500, 755), (756, 1011)]), (900, 900, [])],
]


@needs_kv_bounds
@pytest.mark.parametrize("seqs", CASES)
def test_kv_bounds_matches_reference_and_unbounded(seqs):
    q, k, v, page_table, cu_q, seqused_k, ranges, window = make_inputs(seqs)
    common = dict(
        cu_seqlens_q=cu_q,
        max_seqlen_q=max(s[0] for s in seqs),
        seqused_k=seqused_k,
        page_table=page_table,
        aux_tensors=[ranges],
    )
    out, _ = flash_attn_varlen_func(
        q, k, v, mask_mod=make_prefix_window_mask(window, with_bounds=True), **common
    )
    out_unbounded, _ = flash_attn_varlen_func(
        q, k, v, mask_mod=make_prefix_window_mask(window, with_bounds=False), **common
    )
    ref = reference(q, k, v, page_table, cu_q, seqused_k, ranges, window)
    torch.testing.assert_close(out.float(), ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out, out_unbounded, atol=0, rtol=0)


@needs_kv_bounds
def test_kv_bounds_skips_blocks():
    seqs = [(4096, 4096, [(300, 555)])]
    q, k, v, page_table, cu_q, seqused_k, ranges, window = make_inputs(seqs)
    num_kv_blocks = (4096 + 127) // 128
    visited = {}
    for with_bounds in (False, True):
        visits = torch.zeros(q.shape[0], num_kv_blocks, device=q.device, dtype=torch.int32)
        flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            max_seqlen_q=4096,
            seqused_k=seqused_k,
            page_table=page_table,
            mask_mod=make_prefix_window_mask(window, with_bounds, record_visits=True),
            aux_tensors=[ranges, visits],
        )
        visited[with_bounds] = visits
    # Unbounded, every row visits every KV block; bounded, rows past the window and
    # the image visit at most (window + 2 tiles) / 128 blocks.
    assert visited[False].sum(1).min().item() == num_kv_blocks
    assert visited[True][2048:].sum(1).max().item() <= (window + 2 * 128) // 128 + 1
    # A skipped block is one the mask removes entirely.
    rows = torch.arange(q.shape[0], device=q.device)[:, None]
    block_start = torch.arange(num_kv_blocks, device=q.device)[None] * 128
    in_window = (block_start <= rows) & (rows - (block_start + 127) < window)
    in_range = (block_start <= ranges[:, 1:]) & (block_start + 127 >= ranges[:, :1])
    assert not ((in_window | in_range) & (visited[True] == 0)).any()


def make_empty_rows_mask(cut: int, with_bounds: bool, inverted: bool = False):
    """Causal, and query rows before `cut` keep no key at all. Tiles whose rows all lie before
    `cut` get the empty bound (0, 0), or the inverted bound (512, 0) if inverted."""

    @cute.jit
    def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        q_abs = q_idx + scalar_to_ssa(seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32)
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
@pytest.mark.parametrize("inverted", [False, True], ids=["empty", "inverted"])
@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("page", [64, 128, None])
def test_empty_kv_bounds(page, num_splits, inverted):
    # (0, 0) (or an inverted range) for whole tiles: the output and LSE equal the unbounded
    # mask's (rows before the cut: output 0, LSE -inf), paged (page smaller than and equal to
    # the KV tile) and not.
    # num_splits=1 compares bit for bit: this tests the bounds, not the split combine. With
    # splits, bounds that drop blocks change which blocks each split gets (and with that the
    # combine's summation order), so the kept rows match to rounding only; the empty rows are
    # still exact.
    if num_splits > 1 and torch.cuda.get_device_capability()[0] == 9:
        pytest.skip("SM90 has no SplitKV forward yet")  # drop once SM90 SplitKV lands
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
        q, k, v, mask_mod=make_empty_rows_mask(cut, True, inverted), return_lse=True, **kv_args
    )
    out_ref, lse_ref = flash_attn_varlen_func(
        q, k, v, mask_mod=make_empty_rows_mask(cut, False), return_lse=True, **kv_args
    )
    tol = dict(atol=0, rtol=0) if num_splits == 1 else dict(atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out, out_ref, **tol)
    torch.testing.assert_close(lse, lse_ref, **tol)
    for b in range(len(seqlen_q)):
        rows = slice(cu_q[b].item(), cu_q[b].item() + cut)
        assert (out[rows] == 0).all()
        # varlen LSE is (heads, total_q) or (total_q, heads), depending on the kernel
        lse_rows = lse[:, rows] if lse.shape[-1] == q.shape[0] else lse[rows]
        assert torch.isneginf(lse_rows).all()
    assert torch.isfinite(out).all()


def test_same_line_kv_bounds_give_different_keys():
    # Two bounds callbacks on one source line must not share a compiled kernel: reusing the
    # narrower one's kernel for the wider bound would skip blocks holding kept keys.
    narrow, wide = (lambda *args: (0, 128)), (lambda *args: (0, 256))  # noqa: E731
    keys = []
    for bounds in (narrow, wide):
        mask_mod = make_prefix_window_mask(1024, with_bounds=False)
        mask_mod.__kv_bounds__ = bounds
        keys.append(hash_callable(mask_mod))
    assert keys[0] != keys[1]


WINDOW = 384


def make_window_mask(with_bounds: bool, cut: int = 0):
    """Causal sliding window of WINDOW keys (seqlen_q == seqlen_k); rows before `cut` keep no
    key. Bounds: [q_idx_min - WINDOW + 1, q_idx_max), empty for tiles before the cut."""

    @cute.jit
    def mask_mod(batch, head, q_idx, kv_idx, seqlen_info, aux_tensors):
        keep = (kv_idx <= q_idx) & (q_idx - kv_idx < scalar_to_ssa(Int32(WINDOW), Int32))
        return keep & (q_idx >= scalar_to_ssa(Int32(cut), Int32))

    @cute.jit
    def kv_bounds(q_idx_min, q_idx_max, seqlen_info, aux_tensors):
        lo = q_idx_min - Int32(WINDOW - 1)
        hi = q_idx_max
        if q_idx_max <= Int32(cut):
            hi = Int32(0)
        return lo, hi

    mask_mod.__vec_size__ = 1
    if with_bounds:
        mask_mod.__kv_bounds__ = kv_bounds
    return mask_mod


def window_reference(q, k, v, cut=0):
    seqlen = q.shape[1]
    g = q.shape[2] // k.shape[2]
    kk, vv = (t.float().repeat_interleave(g, 2) for t in (k, v))
    i = torch.arange(seqlen, device=q.device)
    keep = (i[None] <= i[:, None]) & (i[:, None] - i[None] < WINDOW) & (i[:, None] >= cut)
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), kk) * q.shape[-1] ** -0.5
    p = torch.softmax(s.masked_fill(~keep, -torch.inf), -1).nan_to_num()
    return torch.einsum("bhqk,bkhd->bqhd", p, vv)


def window_inputs(heads_q=8, heads_kv=2, seqlen=2048, d=128, requires_grad=False):
    torch.manual_seed(0)
    return [
        torch.randn(2, seqlen, h, d, device="cuda", dtype=torch.bfloat16).requires_grad_(
            requires_grad
        )
        for h in (heads_q, heads_kv, heads_kv)
    ]


@needs_kv_bounds
@pytest.mark.parametrize("pack_gqa", [False, True])
def test_kv_bounds_dense(pack_gqa):
    # flash_attn_func (not varlen), GQA 8/2 with and without packing the query heads.
    q, k, v = window_inputs()
    out = flash_attn_func(q, k, v, mask_mod=make_window_mask(True), pack_gqa=pack_gqa)[0]
    out_unbounded = flash_attn_func(
        q, k, v, mask_mod=make_window_mask(False), pack_gqa=pack_gqa
    )[0]
    torch.testing.assert_close(out, out_unbounded, atol=0, rtol=0)
    torch.testing.assert_close(out.float(), window_reference(q, k, v), atol=1e-2, rtol=1e-2)


@needs_kv_bounds
def test_kv_bounds_backward_unchanged():
    # The backward does not read __kv_bounds__: with bounds (including tiles whose rows keep no
    # key) the gradients equal the unbounded mask's bit for bit.
    grads = {}
    for with_bounds in (False, True):
        q, k, v = window_inputs(heads_q=4, heads_kv=4, seqlen=1024, requires_grad=True)
        # deterministic: the SM90 backward's dQ is not bit-reproducible run to run otherwise.
        out = flash_attn_func(
            q, k, v, mask_mod=make_window_mask(with_bounds, cut=300), deterministic=True
        )[0]
        torch.manual_seed(1)
        out.backward(torch.randn_like(out))
        grads[with_bounds] = (out.detach(), q.grad, k.grad, v.grad)
    for a, b in zip(grads[False], grads[True]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert all(torch.isfinite(t).all() for t in grads[True])


@needs_kv_bounds
def test_kv_bounds_ignored_with_block_sparsity():
    # With block-sparse tensors the forward visits the blocks they list and does not read
    # __kv_bounds__: the output equals the unbounded mask's bit for bit.
    from torch.nn.attention.flex_attention import create_block_mask

    q, k, v = window_inputs(heads_q=4, heads_kv=4)
    seqlen = q.shape[1]
    tile_m = 256 if torch.cuda.get_device_capability()[0] == 10 else 128

    def window_flex(b, h, q_idx, kv_idx):
        return (kv_idx <= q_idx) & (q_idx - kv_idx < WINDOW)

    bm = create_block_mask(window_flex, 2, 1, seqlen, seqlen, device="cuda",
                           BLOCK_SIZE=(tile_m, 128))
    _, _, mask_cnt, mask_idx, full_cnt, full_idx, *_ = bm.as_tuple()
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=mask_cnt, mask_block_idx=mask_idx, full_block_cnt=full_cnt,
        full_block_idx=full_idx, block_size=(tile_m, 128),
    )
    outs = [
        flash_attn_func(
            q, k, v, mask_mod=make_window_mask(with_bounds), block_sparse_tensors=sparse
        )[0]
        for with_bounds in (False, True)
    ]
    torch.testing.assert_close(outs[0], outs[1], atol=0, rtol=0)
    torch.testing.assert_close(outs[1].float(), window_reference(q, k, v), atol=1e-2, rtol=1e-2)
