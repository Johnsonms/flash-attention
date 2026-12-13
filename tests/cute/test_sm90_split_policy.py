# SM90 automatic split count (num_splits < 1): decode (max_seqlen_q == 1) uses a short-span policy,
# other calls the occupancy heuristic; block sparsity, a fixed seqlen_k_per_split and caller-built
# scheduler metadata stay unsplit.
import math
import os
from contextlib import contextmanager
from unittest import mock

import pytest
import torch

from flash_attn.cute import interface
from flash_attn.cute.config import num_splits_heuristic, num_splits_heuristic_sm90_decode, select_fwd_config
from flash_attn.cute.interface import _flash_attn_fwd
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@contextmanager
def selected_config():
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


@pytest.mark.parametrize(
    "total_mblocks,num_n_blocks,expected",
    [
        (8, 66, num_splits_heuristic(8, 132, 66, 128)),  # long decode span, sparse grid: occupancy
        (64, 32, 1),  # short span, a quarter wave of blocks: unsplit
        (8, 32, num_splits_heuristic(8, 132, 32, 128)),  # short span, sparse grid: occupancy
    ],
)
def test_sm90_decode_policy(total_mblocks, num_n_blocks, expected):
    assert num_splits_heuristic_sm90_decode(total_mblocks, 132, num_n_blocks, 128) == expected


@pytest.mark.skipif(not IS_SM90, reason="SM90 SplitKV")
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_decode_auto_split():
    """num_splits=0: a single long decode sequence is split, and the result is unchanged."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(*s, device="cuda", dtype=torch.bfloat16) for s in
               ((1, 1, 32, 128), (1, 16384, 8, 128), (1, 16384, 8, 128)))
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(q, k, v, causal=True, num_splits=0, return_lse=True)[:2]
    if is_fake_mode():
        return
    assert sel["config"].num_splits > 1
    assert sel["combine_calls"] == 1
    kr, vr = k.repeat_interleave(4, dim=2).float(), v.repeat_interleave(4, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), kr) / math.sqrt(128)
    ref = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, dim=-1), vr)
    assert (out.float() - ref).abs().max().item() <= 2e-2
    assert (lse - torch.logsumexp(s, dim=-1)).abs().max().item() <= 1e-3
