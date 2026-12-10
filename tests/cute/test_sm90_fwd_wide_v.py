"""SM90 forward with head_dim_v > head_dim.

The SM90 forward writes O into Q's shared-memory buffer, so with a wider V the buffer is sized
for O, and the default tile is shrunk to fit. These cases compare against an FP32 reference.
"""

import os

import pytest
import torch

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func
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
        # address.
        (64, 192),
        # Main: O overlapped sK inside the struct at the default (128, 128).
        (128, 192),
        # Defaults that change to fit: (192, 128) non-RS and (128, 96).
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
        # Irregular head dim: must keep paged TMA (non-causal default tile_n 144).
        (88, 128, 144, False),
        (120, 256, 128, True),  # irregular head dim: keeps paged TMA with tile_m 64
        (128, 256, 128, True),  # regular head dims keep paged TMA with tile_m 64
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
