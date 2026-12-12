"""SM90 forward with head_dim_v > head_dim.

The SM90 forward writes O at Q's shared-memory address. With a wider V, O runs over sK and sP
(no longer read by then), and the allocation is padded when O would end past it. These cases
compare against an FP32 reference.
"""

import os

import pytest
import torch

from flash_attn.cute import flash_attn_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0")) == 1
IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9

pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 forward")


def reference(q, k, v, causal):
    """FP32 attention for (b, s, h, d) tensors, causal aligned bottom-right."""
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * q.shape[-1] ** -0.5
    if causal:
        seqlen_q, seqlen_k = scores.shape[-2:]
        rows = torch.arange(seqlen_q, device=q.device)[:, None]
        keys = torch.arange(seqlen_k, device=q.device)[None, :]
        scores = scores.masked_fill(keys > rows + seqlen_k - seqlen_q, float("-inf"))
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
        # Main: ptxas out of registers (tile_m 192) or a launch failure (shared memory). The
        # tile now comes from the head_dim_v row.
        (64, 256),
        (96, 192),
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
