# Forward with block-sparse lists that carry only mask blocks (full_block_cnt is None): every needed
# block is listed as a mask block and applies mask_mod. The result must match the full + mask lists
# and an fp32 reference. Building the lists reads the block counts on the host, so this file does
# not support the fake-tensor compile pass (like the other block-sparsity tests).
import math

import pytest
import torch

from flash_attn.cute.block_sparsity import BlockSparseTensorsTorch
from flash_attn.cute.compute_block_sparsity import compute_block_sparsity
from flash_attn.cute.interface import _flash_attn_fwd
from mask_mod_definitions import get_mask_pair

ARCH = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
pytestmark = pytest.mark.skipif(ARCH not in (9, 10, 11), reason="forward block sparsity: SM90 / SM100 / SM110")
# Block size of the lists: one forward Q tile by one K/V tile. SM100 / SM110 process two 128-row Q
# tiles per CTA (q_stage=2), so their block rows are 256.
TILE_N = 128
TILE_M = 256 if ARCH in (10, 11) else 128


def reference(q, k, v, keep):
    """q (b, sq, h, d), k / v (b, sk, h, d), keep (sq, sk) bool."""
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k.float()) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~keep, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", torch.nan_to_num(torch.softmax(s, dim=-1)), v.float())


def merge_into_mask_lists(blocks):
    """List every needed block (mask and full) as a mask block, in ascending order."""
    mask_cnt, mask_idx = blocks.mask_block_cnt.cpu(), blocks.mask_block_idx.cpu()
    full_cnt, full_idx = blocks.full_block_cnt.cpu(), blocks.full_block_idx.cpu()
    cnt = mask_cnt + full_cnt
    idx = torch.zeros_like(mask_idx)  # last dim: the number of n blocks
    for pos in torch.cartesian_prod(*(torch.arange(n) for n in cnt.shape)).tolist():
        pos = tuple(pos)
        merged = torch.cat([mask_idx[pos][: mask_cnt[pos]], full_idx[pos][: full_cnt[pos]]]).sort().values
        idx[pos][: len(merged)] = merged
    return cnt.cuda(), idx.cuda()


@pytest.mark.parametrize("mask_name", ["mini_causal", "prefix_lm", "block_diagonal"])
@pytest.mark.parametrize("seqlen", [256, 640])
def test_mask_only_block_lists(mask_name, seqlen):
    torch.manual_seed(0)
    b, h, d = 2, 4, 128
    q, k, v = (torch.randn(b, seqlen, h, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    cute_mask, flex_mask = get_mask_pair(mask_name, seqlen_q=seqlen, seqlen_k=seqlen)
    blocks = compute_block_sparsity(
        tile_m=TILE_M,
        tile_n=TILE_N,
        batch_size=b,
        num_heads=h,
        seqlen_q=seqlen,
        seqlen_k=seqlen,
        mask_mod=cute_mask,
        aux_tensors=None,
        device="cuda",
    )
    full_lists = BlockSparseTensorsTorch(
        mask_block_cnt=blocks.mask_block_cnt,
        mask_block_idx=blocks.mask_block_idx,
        full_block_cnt=blocks.full_block_cnt,
        full_block_idx=blocks.full_block_idx,
        block_size=(TILE_M, TILE_N),
    )
    mask_only = BlockSparseTensorsTorch(
        *merge_into_mask_lists(blocks), block_size=(TILE_M, TILE_N)
    )
    outs = {
        name: _flash_attn_fwd(q, k, v, mask_mod=cute_mask, block_sparse_tensors=lists)[0]
        for name, lists in (("full", full_lists), ("mask_only", mask_only))
    }
    idx = torch.arange(seqlen, device="cuda")
    keep = flex_mask(0, 0, idx[:, None], idx[None, :])
    ref = reference(q, k, v, keep)
    for out in outs.values():
        assert (out.float() - ref).abs().max().item() <= 2e-2
    assert (outs["mask_only"].float() - outs["full"].float()).abs().max().item() <= 1e-2
