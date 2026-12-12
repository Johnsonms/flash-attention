"""SM90 forward with head_dim_v > head_dim, against an FP32 reference."""

import pytest
import torch

from flash_attn.cute.interface import _flash_attn_fwd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="SM90 forward",
)


def reference(q, k, v, causal):
    scores = torch.einsum("bshd,bthd->bhst", q.float(), k.float()) * q.shape[-1] ** -0.5
    if causal:  # seqlen_q == seqlen_k
        scores = scores.masked_fill(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    return torch.einsum("bhst,bthd->bshd", scores.softmax(-1), v.float())


# (64, 192): O used to end past the shared-memory allocation, an illegal address on H100.
# (64, 256), (192, 256): the head_dim row's tile ran out of registers or shared memory.
@pytest.mark.parametrize(
    ("d", "dv", "causal"),
    [(64, 192, False), (64, 192, True), (64, 256, False), (192, 256, False)],
)
def test_sm90_fwd_wide_v(d, dv, causal):
    torch.manual_seed(0)
    q, k = (torch.randn(2, 1000, 4, d, device="cuda", dtype=torch.bfloat16) for _ in range(2))
    v = torch.randn(2, 1000, 4, dv, device="cuda", dtype=torch.bfloat16)
    out = _flash_attn_fwd(q, k, v, causal=causal)[0]
    ref = reference(q, k, v, causal)
    # No worse than twice the BF16 rounding of the reference.
    ref_err = (ref.to(out.dtype).float() - ref).abs().max().item()
    assert (out.float() - ref).abs().max().item() <= 2 * ref_err + 1e-5
