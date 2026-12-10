"""SM90 forward with head_dim_v > head_dim.

The SM90 forward writes O at Q's shared-memory address. With a wider V, O runs over sK and sP
(no longer read by then) and the allocation is padded when O would end past it. These cases
compare against an FP32 reference.
"""

import os
from itertools import accumulate

import cutlass.cute as cute
import pytest
import torch

from torch.nn.attention.flex_attention import create_block_mask

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0")) == 1
IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9

pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 forward")


def reference(q, k, v, causal, k_len=None):
    """FP32 attention for (b, s, h, d) tensors; keys at or past k_len[b] are masked."""
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * q.shape[-1] ** -0.5
    seqlen_q, seqlen_k = scores.shape[-2:]
    keys = torch.arange(seqlen_k, device=q.device)
    lengths = torch.full((q.shape[0],), seqlen_k, device=q.device) if k_len is None else k_len
    mask = keys[None, :] >= lengths[:, None]  # (b, t)
    mask = mask[:, None, None, :].expand(-1, 1, seqlen_q, -1)
    if causal:
        rows = torch.arange(seqlen_q, device=q.device)[:, None]
        diagonal = lengths[:, None, None] - seqlen_q  # bottom-right aligned
        mask = mask | (keys[None, None, :] > rows[None] + diagonal)[:, None]
    scores = scores.masked_fill(mask, float("-inf"))
    return torch.einsum("bhst,bthd->bshd", scores.softmax(-1), v.float())


def assert_close_to_reference(out, ref):
    # The kernel may be no worse than twice the BF16 rounding of the reference.
    ref_err = (ref.to(out.dtype).float() - ref).abs().max().item()
    err = (out.float() - ref).abs().max().item()
    assert err <= 2 * ref_err + 1e-5, (err, ref_err)


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize(
    ("d", "dv"),
    [
        # Main: O ran past the end of shared memory at the default (192, 128), an illegal
        # address. The allocation is now padded to hold O.
        (64, 192),
        # O overlaps sK (and sP) inside the struct; (128, 192) keeps main's default, (96, 128)
        # and (128, 256) take a narrower tile_n (faster on H100).
        (128, 192),
        (96, 128),
        (128, 256),
        # Main: ptxas out of registers (tile_m 192) and a launch failure (shared memory).
        (96, 256),
        (192, 256),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fwd_wide_v(d, dv, causal):
    torch.manual_seed(0)
    batch, seqlen, heads = 2, 1000, 4
    q = torch.randn(batch, seqlen, heads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen, heads, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, seqlen, heads, dv, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v, causal=causal)
    out = out[0] if isinstance(out, tuple) else out
    if is_fake_mode():
        return
    assert_close_to_reference(out, reference(q, k, v, causal))


@pytest.mark.parametrize(
    ("d", "dv", "page_size", "causal"),
    [
        # Irregular head dims must keep paged TMA (tile_n = page_size); O overlaps sK.
        (88, 128, 144, False),
        (120, 256, 128, True),
        (128, 256, 128, True),  # regular head dims
        # Main's (192, 144) needs 234496 bytes; the fit keeps tile_n = 144 with tile_m 128.
        (72, 168, 144, False),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fwd_wide_v_paged(d, dv, page_size, causal):
    torch.manual_seed(0)
    batch, heads, seqlen_q = 2, 4, 129
    k_lengths = [300, 517]
    pages_per_seq = (max(k_lengths) + page_size - 1) // page_size
    capacity = pages_per_seq * page_size
    num_pages = batch * pages_per_seq
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).reshape(
        batch, pages_per_seq
    )
    k = torch.randn(batch, capacity, heads, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, capacity, heads, dv, device="cuda", dtype=torch.bfloat16)
    k_paged = torch.empty(num_pages, page_size, heads, d, device="cuda", dtype=torch.bfloat16)
    v_paged = torch.empty(num_pages, page_size, heads, dv, device="cuda", dtype=torch.bfloat16)
    for b in range(batch):
        k_paged[page_table[b].long()] = k[b].view(pages_per_seq, page_size, heads, d)
        v_paged[page_table[b].long()] = v[b].view(pages_per_seq, page_size, heads, dv)
    q = torch.randn(batch, seqlen_q, heads, d, device="cuda", dtype=torch.bfloat16)
    seqused_k = torch.tensor(k_lengths, device="cuda", dtype=torch.int32)
    out = flash_attn_varlen_func(
        q,
        k_paged,
        v_paged,
        seqused_k=seqused_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=capacity,
        page_table=page_table,
        causal=causal,
        num_splits=1,
    )
    out = out[0] if isinstance(out, tuple) else out
    if is_fake_mode():
        return
    assert_close_to_reference(out, reference(q, k, v, causal, k_len=seqused_k))


@pytest.mark.parametrize(
    ("d", "dv", "block_size", "seqlen"),
    [
        # O overlaps sK at main's tiles.
        (96, 128, (192, 144), 576),
        (72, 200, (128, 128), 512),
        (128, 256, (128, 128), 512),
        # Main's (128, 128) needs 238592 bytes; the fit keeps tile_n = 128 with tile_m 64.
        (88, 248, (128, 128), 512),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fwd_wide_v_block_sparse(d, dv, block_size, seqlen):
    # SM90 block sparsity needs tile_n equal to the sparse KV block (checked when the forward
    # normalizes the block-sparse tensors), so the shared-memory fit keeps tile_n.
    torch.manual_seed(0)
    batch, heads = 1, 4
    block_q, block_kv = block_size

    def block_causal(b, h, q_idx, kv_idx):
        return (kv_idx // block_kv) * block_kv <= (q_idx // block_q) * block_q + block_q - 1

    bm = create_block_mask(
        block_causal, batch, heads, seqlen, seqlen, device="cuda", BLOCK_SIZE=block_size
    )
    kv_cnt, kv_idx, full_cnt, full_idx = bm.as_tuple()[2:6]
    sparse = BlockSparseTensorsTorch(
        mask_block_cnt=kv_cnt,
        mask_block_idx=kv_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=block_size,
    )
    q = torch.randn(batch, seqlen, heads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(batch, seqlen, heads, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(batch, seqlen, heads, dv, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v, block_sparse_tensors=sparse)
    out = out[0] if isinstance(out, tuple) else out
    if is_fake_mode():
        return
    rows = torch.arange(seqlen, device="cuda")
    keep = block_causal(0, 0, rows[:, None], rows[None, :])
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * d**-0.5
    ref = torch.einsum(
        "bhst,bthd->bshd", scores.masked_fill(~keep, float("-inf")).softmax(-1), v.float()
    )
    assert_close_to_reference(out, ref)


@cute.jit
def _causal_mask_mod(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    return n_idx <= m_idx


def _varlen_block_sparsity(offsets, heads, block_q, block_kv):
    """Causal block-sparse metadata for varlen Q = K, built with tensor ops on host lists, as
    compute_block_sparsity lays it out (checked equal on these cases). That helper reads lengths
    and runs its own kernel, which the fake-tensor compile pass cannot do."""
    seqlens = [b - a for a, b in zip(offsets, offsets[1:])]
    counts = {"mask": [], "full": []}
    indices = {"mask": [], "full": []}
    m_blocks, idx_sizes = [], []
    for s in seqlens:
        num_m, num_n = -(-s // block_q), -(-s // block_kv)
        m_blocks.append(num_m)
        idx_sizes.append(num_m * num_n)
        for i in range(num_m):
            first_row, last_row = i * block_q, min(s, (i + 1) * block_q) - 1
            rows = {"mask": [], "full": []}
            for j in range(num_n):
                first_col, last_col = j * block_kv, min(s, (j + 1) * block_kv) - 1
                if first_col <= last_row:
                    rows["full" if last_col <= first_row else "mask"].append(j)
            for kind, cols in rows.items():
                counts[kind].append(len(cols))
                indices[kind].extend(cols + [0] * (num_n - len(cols)))

    def per_head(values):
        t = torch.tensor(values, device="cuda", dtype=torch.int32)
        return t.expand(heads, -1).contiguous()

    def cumulative(values):
        return torch.tensor(list(accumulate(values, initial=0)), device="cuda", dtype=torch.int32)

    return BlockSparseTensorsTorch(
        mask_block_cnt=per_head(counts["mask"]),
        mask_block_idx=per_head(indices["mask"]),
        full_block_cnt=per_head(counts["full"]),
        full_block_idx=per_head(indices["full"]),
        cu_total_m_blocks=cumulative(m_blocks),
        cu_block_idx_offsets=cumulative(idx_sizes),
        block_size=(block_q, block_kv),
    )

@pytest.mark.parametrize(
    ("d", "dv", "block_size"),
    [
        # Varlen block sparsity fixes the tile to the sparse blocks; O overlaps sK and sP.
        (72, 256, (128, 128)),
        (192, 208, (128, 112)),
        (72, 192, (192, 128)),
        (184, 248, (128, 96)),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_fwd_wide_v_varlen_block_sparse(d, dv, block_size):
    torch.manual_seed(0)
    heads, (block_q, block_kv) = 2, block_size
    seqlens = [600, 1025, 257]
    offsets = list(accumulate(seqlens, initial=0))
    cu_seqlens = torch.tensor(offsets, device="cuda", dtype=torch.int32)
    sparse = _varlen_block_sparsity(offsets, heads, block_q, block_kv)
    q = torch.randn(offsets[-1], heads, d, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(offsets[-1], heads, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(offsets[-1], heads, dv, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max(seqlens),
        max_seqlen_k=max(seqlens),
        mask_mod=_causal_mask_mod,
        block_sparse_tensors=sparse,
    )
    out = out[0] if isinstance(out, tuple) else out
    if is_fake_mode():
        return
    for b in range(len(seqlens)):
        rows = slice(offsets[b], offsets[b + 1])
        ref = reference(q[rows][None], k[rows][None], v[rows][None], causal=True)[0]
        assert_close_to_reference(out[rows], ref)
