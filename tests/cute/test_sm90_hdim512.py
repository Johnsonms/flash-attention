# SM90 forward at head dim 512: two MMA warpgroups split N, P goes through shared memory, one K/V
# stage (the stage count is the most of (2, 1) whose layout fits SM90 shared memory). Compared
# against an fp32 PyTorch reference. Also runs an explicit head dim 256 tile that fits only with
# one stage.
import math
import os

import pytest
import torch

from flash_attn.cute.config import sm90_fwd_num_stages
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 head dim 512")


def reference(q, k, v, causal):
    """q (b, sq, h, d), k / v (b, sk, hk, d); bottom-right aligned causal mask."""
    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    k = k.repeat_interleave(h // hk, dim=2).float()
    v = v.repeat_interleave(h // hk, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) / math.sqrt(d)
    if causal:
        qi = torch.arange(sq, device=q.device)[:, None] + sk - sq
        ki = torch.arange(sk, device=q.device)[None, :]
        s = s.masked_fill(ki > qi, float("-inf"))
    return torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), v), torch.logsumexp(s, dim=-1)


def check(out, lse, ref_out, ref_lse):
    assert (out.float() - ref_out).abs().max().item() <= 2e-2
    assert (lse - ref_lse).abs().max().item() <= 1e-3


def rand(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


@pytest.mark.parametrize("seqlen_q", [1, 5, 300])
@pytest.mark.parametrize("page_size", [1, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_hdim512_paged(page_size, seqlen_q):
    """Paged KV with GQA 8 (pack-GQA): decode, MTP verify and extend."""
    torch.manual_seed(0)
    b, sk, h, hk, d = 2, 1103, 32, 4, 512
    pages_per_seq = (sk + page_size - 1) // page_size
    k_cache = rand(b * pages_per_seq, page_size, hk, d) * 0.3
    v_cache = rand(b * pages_per_seq, page_size, hk, d)
    page_table = torch.randperm(b * pages_per_seq, device="cuda", dtype=torch.int32).view(b, -1)
    used_k = torch.tensor([sk, 517], device="cuda", dtype=torch.int32)
    q = rand(b, seqlen_q, h, d) * 0.3
    out, lse = _flash_attn_fwd(
        q, k_cache, v_cache, page_table=page_table, seqused_k=used_k, causal=True,
        return_lse=True,
    )[:2]
    if is_fake_mode():
        return
    k = k_cache[page_table.long()].flatten(1, 2)
    v = v_cache[page_table.long()].flatten(1, 2)
    for i, n in enumerate(used_k.tolist()):
        ro, rl = reference(q[i : i + 1], k[i : i + 1, :n], v[i : i + 1, :n], causal=True)
        check(out[i : i + 1], lse[i : i + 1], ro, rl)


@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_hdim512_dense(causal):
    """Dense prefill, MHA, sequence lengths that are not tile multiples."""
    torch.manual_seed(0)
    q, k, v = rand(2, 333, 8, 512) * 0.3, rand(2, 777, 8, 512) * 0.3, rand(2, 777, 8, 512)
    out, lse = _flash_attn_fwd(q, k, v, causal=causal, return_lse=True)[:2]
    if is_fake_mode():
        return
    check(out, lse, *reference(q, k, v, causal))


@pytest.mark.parametrize("causal", [False, True])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_hdim256_one_stage_tile(causal):
    """An explicit (128, 128) tile at head dim 256 needs 328,704 bytes with two K/V stages; it now
    runs with one stage instead of being rejected."""
    assert sm90_fwd_num_stages(128, 128, True, 256, 256) == 1
    torch.manual_seed(0)
    q, k, v = rand(2, 333, 8, 256) * 0.3, rand(2, 777, 8, 256) * 0.3, rand(2, 777, 8, 256)
    out, lse = _flash_attn_fwd(
        q, k, v, causal=causal, return_lse=True, tile_mn=(128, 128)
    )[:2]
    if is_fake_mode():
        return
    check(out, lse, *reference(q, k, v, causal))
