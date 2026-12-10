"""The forward launch passes operands without autograd as they are, and detaches only those that
require grad. Forward output and gradients must match the reference either way (GPU)."""
import os

import pytest
import torch

from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

# Two-pass CI: under FLASH_ATTENTION_FAKE_TENSOR=1 the test issues its kernels (forward, and the
# backward where grads are on) on fake tensors and returns before its checks.
USE_FAKE_TENSOR = os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0") == "1"

def _grad_cases():
    return ["none", "q", "kv", "qkv", "no_grad", "inference_mode", "view"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("case", _grad_cases())
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_forward_operands_autograd(case):
    from flash_attn.cute.interface import flash_attn_func
    from flash_attn.cute.testing import attention_ref

    torch.manual_seed(0)
    b, s, h, d = 2, 128, 4, 64
    grad_of = {"q": [0], "kv": [1, 2], "qkv": [0, 1, 2], "no_grad": [0]}.get(case, [])
    q, k, v = [torch.randn(b, s, h, d, device="cuda", dtype=torch.bfloat16).requires_grad_(i in grad_of)
               for i in range(3)]
    if case == "view":  # q is a strided view of a larger buffer, without autograd
        q = torch.randn(b, s, 2 * h, d, device="cuda", dtype=torch.bfloat16)[:, :, h:]
    ref, _ = attention_ref(*(t.detach().float() for t in (q, k, v)), causal=True)
    if case == "no_grad":
        with torch.no_grad():
            out = flash_attn_func(q, k, v, causal=True)
    elif case == "inference_mode":
        with torch.inference_mode():
            out = flash_attn_func(q, k, v, causal=True)
    else:
        out = flash_attn_func(q, k, v, causal=True)
    out = out[0] if isinstance(out, tuple) else out
    if is_fake_mode():
        if out.requires_grad:
            out.backward(torch.randn_like(out))
        return
    assert (out.float() - ref).abs().max().item() < 2e-2
    assert out.requires_grad == (bool(grad_of) and case != "no_grad")
    if out.requires_grad:
        g = torch.randn_like(out)
        out.backward(g)
        qr, kr, vr = (t.detach().float().requires_grad_(i in grad_of) for i, t in enumerate((q, k, v)))
        ref_out, _ = attention_ref(qr, kr, vr, causal=True)
        ref_out.backward(g.float())
        for i, (t, tr) in enumerate(zip((q, k, v), (qr, kr, vr))):
            if i in grad_of:
                assert t.grad is not None
                assert (t.grad.float() - tr.grad).abs().max().item() < 5e-2
            else:
                assert t.grad is None
