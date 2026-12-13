# SM90 forward at head dim 512: two MMA warpgroups split N, P goes through shared memory, one K/V
# stage. Compared against an fp32 PyTorch reference; also checks the decode SplitKV policy.
import math
import os
from contextlib import contextmanager
from unittest import mock

import pytest
import torch

from flash_attn.cute import interface
from flash_attn.cute.config import select_fwd_config
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 head dim 512")


@contextmanager
def selected_config():
    """Record the selected forward config and count the combine launches."""
    selected = {"combine_calls": 0}
    combine = interface._flash_attn_fwd_combine

    def capture(inputs):
        selected["config"] = select_fwd_config(inputs)
        return selected["config"]

    def count_combine(*args, **kwargs):
        selected["combine_calls"] += 1
        return combine(*args, **kwargs)

    count_combine.compile_cache = combine.compile_cache
    with (
        mock.patch("flash_attn.cute.interface.select_fwd_config", side_effect=capture),
        mock.patch("flash_attn.cute.interface._flash_attn_fwd_combine", new=count_combine),
    ):
        yield selected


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


@pytest.mark.parametrize("num_splits", [1, 3])
@pytest.mark.parametrize("seqlen_q", [1, 5, 300])
@pytest.mark.parametrize("page_size", [1, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_hdim512_paged(page_size, seqlen_q, num_splits):
    """Paged KV with GQA 8 (pack-GQA), decode / MTP verify / extend, unsplit and split."""
    torch.manual_seed(0)
    b, sk, h, hk, d = 2, 1103, 32, 4, 512
    pages_per_seq = (sk + page_size - 1) // page_size
    k_cache = rand(b * pages_per_seq, page_size, hk, d) * 0.3
    v_cache = rand(b * pages_per_seq, page_size, hk, d)
    page_table = torch.randperm(b * pages_per_seq, device="cuda", dtype=torch.int32).view(b, -1)
    used_k = torch.tensor([sk, 517], device="cuda", dtype=torch.int32)
    q = rand(b, seqlen_q, h, d) * 0.3
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=used_k,
            causal=True,
            num_splits=num_splits,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert sel["config"].num_splits == num_splits
    assert sel["combine_calls"] == (1 if num_splits > 1 else 0)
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


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_decode_auto_split():
    """num_splits=0: a single long decode sequence is split, and the result is unchanged."""
    torch.manual_seed(0)
    q, k, v = rand(1, 1, 32, 128), rand(1, 16384, 8, 128), rand(1, 16384, 8, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(q, k, v, causal=True, num_splits=0, return_lse=True)[:2]
    if is_fake_mode():
        return
    assert sel["config"].num_splits > 1
    assert sel["combine_calls"] == 1
    check(out, lse, *reference(q, k, v, causal=True))
