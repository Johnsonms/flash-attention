"""vLLM fork rule: causal and the window are applied together with a mask_mod (the kernel masks
the scores with both), instead of being ignored. Checked against an FP32 reference of the
intersection, forward and SM90 backward."""
import math
import os

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import utils
from flash_attn.cute.interface import flash_attn_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode
from mask_mod_definitions import cute_block_diagonal_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"
IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@cute.jit
def block_diagonal_96_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    """Blocks of 96 do not line up with the tiles, so the mask rejects keys inside the causal
    boundary tiles as well as whole tiles below the diagonal."""
    block = utils.scalar_to_ssa(96, cutlass.Int32)
    return (m_idx // block) == (n_idx // block)


MASKS = {128: cute_block_diagonal_mask, 96: block_diagonal_96_mask}
CASES = [(True, (None, None)), (False, (16, 0)), (False, (40, -8)), (True, (24, None))]


def _keep(s, block, causal, window, device):
    i = torch.arange(s, device=device)[:, None]
    j = torch.arange(s, device=device)[None, :]
    keep = (i // block) == (j // block)
    left, right = window
    if causal:
        right = 0
    if left is not None:
        keep &= j >= i - left
    if right is not None:
        keep &= j <= i + right
    return keep


def _ref(q, k, v, keep):
    """q, k, v (s, h, d); rows with no key give 0 and LSE -inf."""
    s = torch.einsum("qhd,khd->hqk", q, k) / math.sqrt(q.shape[-1])
    s = s.masked_fill(~keep, float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - torch.where(torch.isinf(lse), torch.zeros_like(lse), lse)[..., None])
    return torch.einsum("hqk,khd->qhd", p.nan_to_num(0.0), v), lse


@pytest.mark.parametrize("block", [128, 96])
@pytest.mark.parametrize("causal,window", CASES, ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_causal_and_window_compose_with_mask_mod(causal, window, block):
    torch.manual_seed(0)
    b, s, h, d = 1, 256, 2, 64
    q, k, v = (torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    out, lse = flash_attn_func(q, k, v, causal=causal, window_size=window,
                               mask_mod=MASKS[block], return_lse=True)
    if is_fake_mode():
        return
    out_ref, lse_ref = _ref(*(t[0].float() for t in (q, k, v)), _keep(s, block, causal, window, "cuda"))
    assert (out[0].float() - out_ref).abs().max().item() < 2e-2
    assert torch.equal(torch.isneginf(lse[0]), torch.isneginf(lse_ref))
    finite = torch.isfinite(lse_ref)
    assert (lse[0][finite] - lse_ref[finite]).abs().max().item() < 1e-2


@pytest.mark.skipif(not IS_SM90, reason="SM90 backward")
@pytest.mark.parametrize("block", [128, 96])
@pytest.mark.parametrize("causal,window", [(True, (None, None)), (False, (16, 0))], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_causal_and_window_compose_with_mask_mod_backward(causal, window, block):
    torch.manual_seed(0)
    b, s, h, d = 1, 256, 2, 64
    q, k, v = (
        torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    )
    g = torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16)
    out = flash_attn_func(q, k, v, causal=causal, window_size=window, mask_mod=MASKS[block])
    out = out[0] if isinstance(out, tuple) else out
    grads = torch.autograd.grad(out, (q, k, v), g)
    if is_fake_mode():
        return
    qd, kd, vd = (t.detach()[0].double().requires_grad_() for t in (q, k, v))
    out_ref, _ = _ref(qd, kd, vd, _keep(s, block, causal, window, "cuda"))
    grads_ref = torch.autograd.grad(out_ref, (qd, kd, vd), g[0].double())
    for name, a, r in zip(("O", "dQ", "dK", "dV"), (out, *grads), (out_ref, *grads_ref)):
        err = (a[0].double() - r).abs().max().item()
        assert err < 3e-2 * max(1.0, r.abs().max().item()), f"{name}: {err}"
