"""rel_bias: an additive relative-position bias, rel_bias[q, h, q + seqlen_k - seqlen_q - k] for
0 <= q + seqlen_k - seqlen_q - k < extent. The SM100 forward stages the band through shared memory;
every path must give the bits of the same bias as a plain score_mod."""

import math

import pytest
import torch

from flash_attn.cute.interface import _flash_attn_fwd, _rel_bias_score_mod

ARCH = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0
pytestmark = pytest.mark.skipif(ARCH not in (9, 10, 11), reason="SM90 / SM100 / SM110 forward")


def varlen_inputs(lengths_q, lengths_k, heads, heads_kv, dim, extent, dtype=torch.bfloat16, seed=0, dim_v=None):
    torch.manual_seed(seed)
    cu_q = torch.tensor((0,) + tuple(lengths_q), device="cuda").cumsum(0).int()
    cu_k = torch.tensor((0,) + tuple(lengths_k), device="cuda").cumsum(0).int()
    q = torch.randn(int(cu_q[-1]), heads, dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(int(cu_k[-1]), heads_kv, dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(int(cu_k[-1]), heads_kv, dim_v or dim, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(int(cu_q[-1]), heads, extent, device="cuda", dtype=dtype)
    return q, k, v, bias, cu_q, cu_k


def reference(q, k, v, bias, cu_q, cu_k, causal, window):
    """FP32, per sequence; window = window_size_left (right 0) or None."""
    outs, extent, dim = [], bias.shape[-1], q.shape[-1]
    for i in range(len(cu_q) - 1):
        qs, ks = slice(cu_q[i], cu_q[i + 1]), slice(cu_k[i], cu_k[i + 1])
        sq, sk = qs.stop - qs.start, ks.stop - ks.start
        group = q.shape[1] // k.shape[1]
        kf = k[ks].float().repeat_interleave(group, 1)
        vf = v[ks].float().repeat_interleave(group, 1)
        s = torch.einsum("qhd,khd->hqk", q[qs].float(), kf) / math.sqrt(dim)
        rel = (torch.arange(sq, device="cuda")[:, None] + sk - sq) - torch.arange(sk, device="cuda")[None]
        b = bias[qs].float().permute(1, 0, 2)
        s = s + torch.where((rel >= 0) & (rel < extent), b.gather(2, rel.clamp(0, extent - 1).expand(b.shape[0], -1, -1)), 0.0)
        if causal:
            s = s.masked_fill(rel < 0, -torch.inf)
        if window is not None:
            s = s.masked_fill(rel > window, -torch.inf)
        outs.append(torch.einsum("hqk,khd->qhd", s.softmax(-1), vf))
    return torch.cat(outs)


def run(q, k, v, cu_q, cu_k, causal, window, **kwargs):
    return _flash_attn_fwd(
        q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=int((cu_q[1:] - cu_q[:-1]).max()), max_seqlen_k=int((cu_k[1:] - cu_k[:-1]).max()),
        causal=causal, window_size_left=window, window_size_right=0 if window is not None else None,
        pack_gqa=False, return_lse=True, **kwargs,
    )[:2]


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("window", [None, 511])
@pytest.mark.parametrize("extent", [64, 1024])
@pytest.mark.parametrize(
    "lengths_q,lengths_k",
    [((2048, 700, 1500), (2048, 700, 1500)), ((256, 1, 77), (4096, 3000, 1100)), ((300,), (2500,))],
    ids=["prefill", "extend", "odd"],
)
@pytest.mark.parametrize("dim,dim_v", [(64, 64), (128, 128), (192, 128), (256, 256)])
def test_rel_bias_matches_score_mod(lengths_q, lengths_k, extent, window, causal, dim, dim_v):
    """Same bits as the bias as a plain score_mod (no window, no staging), and close to FP32."""
    if window is not None and not causal:
        pytest.skip("local window cases are causal")
    if ARCH == 9 and (dim, dim_v) == (192, 128):
        pytest.skip("(192, 128) is an SM100 shape")
    q, k, v, bias, cu_q, cu_k = varlen_inputs(lengths_q, lengths_k, 16, 4, dim, extent, dim_v=dim_v)
    out, lse = run(q, k, v, cu_q, cu_k, causal, window, rel_bias=bias)
    out_s, lse_s = run(q, k, v, cu_q, cu_k, causal, window,
                       score_mod=_rel_bias_score_mod(extent, False), aux_tensors=[bias])
    assert torch.equal(out, out_s)
    assert torch.equal(lse, lse_s)
    ref = reference(q, k, v, bias, cu_q, cu_k, causal, window)
    torch.testing.assert_close(out.float(), ref, rtol=0, atol=2e-2)


@pytest.mark.parametrize(
    "dtype,extent", [(torch.float32, 512), (torch.bfloat16, 100)], ids=["fp32-bias", "extent-not-8"]
)
def test_rel_bias_unstaged_inputs(dtype, extent):
    """Bias the band cannot stage (FP32, extent % 8 != 0) goes through score_mod, same bits."""
    q, k, v, bias, cu_q, cu_k = varlen_inputs((1000, 333), (1000, 2000), 16, 4, 128, extent, dtype=dtype)
    out, lse = run(q, k, v, cu_q, cu_k, True, None, rel_bias=bias)
    out_s, lse_s = run(q, k, v, cu_q, cu_k, True, None,
                       score_mod=_rel_bias_score_mod(extent, False), aux_tensors=[bias])
    assert torch.equal(out, out_s) and torch.equal(lse, lse_s)


def test_rel_bias_decode_and_dense():
    """One query per sequence (not staged) and the dense (batch, seqlen_q, heads, extent) form."""
    q, k, v, bias, cu_q, cu_k = varlen_inputs((1, 1, 1), (4096, 37, 900), 16, 4, 128, 256)
    out, _ = run(q, k, v, cu_q, cu_k, True, None, rel_bias=bias)
    torch.testing.assert_close(out.float(), reference(q, k, v, bias, cu_q, cu_k, True, None), rtol=0, atol=2e-2)
    torch.manual_seed(1)
    qd = torch.randn(2, 600, 16, 128, device="cuda", dtype=torch.bfloat16)
    kd, vd = torch.randn(2, 2, 900, 4, 128, device="cuda", dtype=torch.bfloat16)
    bd = torch.randn(2, 600, 16, 256, device="cuda", dtype=torch.bfloat16)
    out_d, lse_d = _flash_attn_fwd(qd, kd, vd, causal=True, rel_bias=bd, return_lse=True)[:2]
    out_s, lse_s = _flash_attn_fwd(qd, kd, vd, causal=True, score_mod=_rel_bias_score_mod(256, True),
                                   aux_tensors=[bd], return_lse=True)[:2]
    assert torch.equal(out_d, out_s) and torch.equal(lse_d, lse_s)


@pytest.mark.parametrize(
    "kwargs,match",
    [
        (dict(aux_tensors=[torch.zeros(1)]), "cannot be combined"),
        (dict(score_mod_window=(10, 0)), "cannot be combined"),
        (dict(softcap=30.0), "softcap"),
    ],
)
def test_rel_bias_rejects_combinations(kwargs, match):
    q, k, v, bias, cu_q, cu_k = varlen_inputs((64,), (64,), 4, 4, 64, 64)
    with pytest.raises(ValueError, match=match):
        run(q, k, v, cu_q, cu_k, True, None, rel_bias=bias, **kwargs)


def test_rel_bias_rejects_wrong_layout():
    q, k, v, bias, cu_q, cu_k = varlen_inputs((64,), (64,), 4, 4, 64, 64)
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        _flash_attn_fwd(q[None], k[None], v[None], causal=True, rel_bias=bias)
