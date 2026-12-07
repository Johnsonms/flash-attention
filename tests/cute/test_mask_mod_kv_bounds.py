"""A mask_mod's __kv_bounds__ lets the forward skip KV blocks it masks entirely."""

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from flash_attn.cute.interface import flash_attn_varlen_func
from flash_attn.cute.utils import scalar_to_ssa, ssa_to_scalar

HAS_KV_BOUNDS = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)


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


@pytest.mark.skipif(not HAS_KV_BOUNDS, reason="__kv_bounds__ is used by the SM90 and SM100 forward")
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


@pytest.mark.skipif(not HAS_KV_BOUNDS, reason="__kv_bounds__ is used by the SM90 and SM100 forward")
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
