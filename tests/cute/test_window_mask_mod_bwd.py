"""With a mask_mod the window is not applied; the backward must ignore it as the forward does."""

import os

import pytest
import torch

from flash_attn.cute.interface import flash_attn_func
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode
from mask_mod_definitions import cute_causal_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"


def _grads(q, k, v, dout, **kwargs):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    out, _ = flash_attn_func(q, k, v, mask_mod=cute_causal_mask, **kwargs)
    return (out.detach(), *torch.autograd.grad(out, (q, k, v), dout))


@pytest.mark.parametrize("window", [(None, -2), (3, -2), (5, 5), (-2, -3)], ids=str)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_window_ignored_with_mask_mod_forward_and_backward(window):
    if torch.cuda.get_device_capability()[0] == 12:
        pytest.skip("no mask_mod backward on SM120")
    gen = torch.Generator(device="cuda").manual_seed(0)
    q, k, v, dout = (
        torch.randn(1, 128, 2, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in range(4)
    )
    base = _grads(q, k, v, dout)
    got = _grads(q, k, v, dout, window_size=window)
    if is_fake_mode():
        return
    for name, a, r in zip(("O", "dQ", "dK", "dV"), got, base):
        err = (a.float() - r.float()).abs().max().item()
        assert err <= 1e-2 * max(1.0, r.float().abs().max().item()), f"{name}: {err}"
    assert all(t.abs().max().item() > 0 for t in got[1:])
