# Copyright (c) 2026, Tri Dao.
"""Public out= on flash_attn_func / flash_attn_varlen_func.

out= writes the forward result into a caller's buffer and returns that same tensor, so a CUDA
graph can capture the call with a fixed output address. The result must be bitwise equal to the
call without out=, a mismatched buffer must raise a clear exception, out= must refuse calls that
autograd would record, and the backward of calls without out= must be unchanged.
"""

import os

import pytest
import torch

from eager_reference import check_against_reference, make_cu_seqlens

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

USE_FAKE_TENSOR = int(os.getenv("FLASH_ATTENTION_FAKE_TENSOR", "0")) == 1

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(USE_FAKE_TENSOR, reason="compares real outputs"),
]

SEED = 20261210


def rand(*shape, dtype=torch.bfloat16, requires_grad=False):
    return torch.randn(*shape, device="cuda", dtype=dtype, requires_grad=requires_grad)


def padded_out(shape, dtype, pad=64):
    """A strided out: padded last-but-one rows, contiguous and aligned last dimension."""
    buf = torch.full((*shape[:-1], shape[-1] + pad), float("nan"), device="cuda", dtype=dtype)
    return buf[..., : shape[-1]]


def assert_written_in_place(res, out, ref):
    assert res[0] is out, "out= must return the caller's tensor"
    assert torch.equal(out, ref), "out= result differs from the call without out="


# ---------------------------------------------------------------------------
# Bitwise equality with the call without out=, written in place.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("hd", [64, 128])
@pytest.mark.parametrize("heads", [(4, 4), (8, 2)], ids=["mha", "gqa"])
@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("layout", ["contiguous", "padded"])
def test_dense_out_matches(dtype, hd, heads, causal, layout):
    torch.manual_seed(SEED)
    h, hkv = heads
    q, k, v = rand(2, 200, h, hd, dtype=dtype), rand(2, 333, hkv, hd, dtype=dtype), rand(2, 333, hkv, hd, dtype=dtype)
    ref, ref_lse = flash_attn_func(q, k, v, causal=causal, return_lse=True)
    shape = (2, 200, h, hd)
    out = torch.empty(shape, device="cuda", dtype=dtype) if layout == "contiguous" else padded_out(shape, dtype)
    ptr = out.data_ptr()
    res = flash_attn_func(q, k, v, causal=causal, return_lse=True, out=out)
    assert_written_in_place(res, out, ref)
    assert out.data_ptr() == ptr
    assert torch.equal(res[1], ref_lse)


@pytest.mark.parametrize("num_splits", [1, 3])
def test_dense_decode_splits_out_matches(num_splits):
    """Split-KV decode writes partials to a workspace and combines into out."""
    torch.manual_seed(SEED)
    q, k, v = rand(4, 1, 8, 128), rand(4, 4096, 2, 128), rand(4, 4096, 2, 128)
    ref, _ = flash_attn_func(q, k, v, num_splits=num_splits)
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_func(q, k, v, num_splits=num_splits, out=out), out, ref)


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
@pytest.mark.parametrize("layout", ["contiguous", "padded"])
def test_varlen_out_matches(causal, layout):
    torch.manual_seed(SEED)
    q_lens, k_lens = (100, 1, 257, 0), (100, 300, 257, 64)
    cu_q, cu_k = make_cu_seqlens(q_lens), make_cu_seqlens(k_lens)
    q, k, v = rand(sum(q_lens), 8, 128), rand(sum(k_lens), 2, 128), rand(sum(k_lens), 2, 128)
    kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max(q_lens), max_seqlen_k=max(k_lens), causal=causal)
    ref, _ = flash_attn_varlen_func(q, k, v, **kw)
    out = torch.empty_like(ref) if layout == "contiguous" else padded_out(tuple(ref.shape), ref.dtype)
    assert_written_in_place(flash_attn_varlen_func(q, k, v, **kw, out=out), out, ref)


@pytest.mark.parametrize("page_size", [16, 128])
@pytest.mark.parametrize("num_splits", [1, 0])
def test_paged_kvcache_out_matches(page_size, num_splits):
    """Decode over paged KV (the CUDA-graph serving shape), batch-shaped Q."""
    torch.manual_seed(SEED)
    lens = [70, 1000, 1, 513]
    per = max(lens) // page_size + 1
    n = len(lens) * per
    k, v = rand(n, page_size, 2, 128), rand(n, page_size, 2, 128)
    table = torch.randperm(n, device="cuda").to(torch.int32).view(len(lens), per)
    used = torch.tensor(lens, device="cuda", dtype=torch.int32)
    q = rand(len(lens), 1, 16, 128)
    kw = dict(page_table=table, seqused_k=used, causal=True, num_splits=num_splits)
    ref, _ = flash_attn_varlen_func(q, k, v, **kw)
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_varlen_func(q, k, v, **kw, out=out), out, ref)


def test_mla_absorbed_paged_out_matches():
    """Absorbed MLA (q rope 64, qv latent 512, 1 KV head): hdim_v 512 needs a 32-byte aligned out."""
    torch.manual_seed(SEED)
    lens, page_size = [70, 1000], 128
    per = max(lens) // page_size + 1
    n = len(lens) * per
    k, v = rand(n, page_size, 1, 64), rand(n, page_size, 1, 512)
    table = torch.randperm(n, device="cuda").to(torch.int32).view(len(lens), per)
    used = torch.tensor(lens, device="cuda", dtype=torch.int32)
    q, qv = rand(len(lens), 1, 16, 64), rand(len(lens), 1, 16, 512)
    kw = dict(qv=qv, page_table=table, seqused_k=used, causal=True)
    ref, _ = flash_attn_varlen_func(q, k, v, **kw)
    out = torch.empty_like(ref)
    assert out.shape == (2, 1, 16, 512)
    assert_written_in_place(flash_attn_varlen_func(q, k, v, **kw, out=out), out, ref)


# ---------------------------------------------------------------------------
# Rejected buffers.
# ---------------------------------------------------------------------------


def _bad_out_cases():
    good = (2, 64, 4, 128)
    return {
        "shape_heads": (lambda: torch.empty(2, 64, 2, 128, device="cuda", dtype=torch.bfloat16), ValueError, "shape"),
        "shape_hdim": (lambda: torch.empty(2, 64, 4, 64, device="cuda", dtype=torch.bfloat16), ValueError, "shape"),
        "shape_flat": (lambda: torch.empty(128, 4, 128, device="cuda", dtype=torch.bfloat16), ValueError, "shape"),
        "dtype_fp16": (lambda: torch.empty(good, device="cuda", dtype=torch.float16), ValueError, "dtype"),
        "dtype_fp32": (lambda: torch.empty(good, device="cuda", dtype=torch.float32), ValueError, "dtype"),
        "device_cpu": (lambda: torch.empty(good, dtype=torch.bfloat16), ValueError, "cpu"),
        "last_dim_strided": (
            lambda: torch.empty(2, 64, 4, 256, device="cuda", dtype=torch.bfloat16)[..., ::2], ValueError, "contiguous last"
        ),
        "broadcast": (
            lambda: torch.empty(1, 64, 4, 128, device="cuda", dtype=torch.bfloat16).expand(good), ValueError, "broadcast"
        ),
        "not_a_tensor": (lambda: [0.0], TypeError, "torch.Tensor"),
    }


@pytest.mark.parametrize("case", list(_bad_out_cases()))
def test_dense_bad_out_raises(case):
    make, exc, match = _bad_out_cases()[case]
    q, k, v = rand(2, 64, 4, 128), rand(2, 64, 4, 128), rand(2, 64, 4, 128)
    with pytest.raises(exc, match=match):
        flash_attn_func(q, k, v, out=make())


def test_varlen_bad_out_raises():
    cu = make_cu_seqlens((64, 64))
    q, k, v = rand(128, 4, 128), rand(128, 4, 128), rand(128, 4, 128)
    kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=64, max_seqlen_k=64)
    with pytest.raises(ValueError, match="shape"):
        flash_attn_varlen_func(q, k, v, **kw, out=torch.empty(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="dtype"):
        flash_attn_varlen_func(q, k, v, **kw, out=torch.empty(128, 4, 128, device="cuda", dtype=torch.float16))
    if torch.cuda.device_count() > 1:
        with pytest.raises(ValueError, match="cuda:1"):
            flash_attn_varlen_func(q, k, v, **kw, out=torch.empty(128, 4, 128, device="cuda:1", dtype=torch.bfloat16))


# ---------------------------------------------------------------------------
# Autograd: out= is inference-only; the backward without out= is unchanged.
# ---------------------------------------------------------------------------


def test_out_rejects_autograd():
    q = rand(2, 64, 4, 128, requires_grad=True)
    k, v = rand(2, 64, 4, 128), rand(2, 64, 4, 128)
    out = torch.empty(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flash_attn_func(q, k, v, out=out)
    sink = torch.zeros(4, device="cuda", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flash_attn_func(q.detach(), k, v, learnable_sink=sink, out=out)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flash_attn_func(q.detach(), k, v, out=out.clone().requires_grad_())


@pytest.mark.parametrize("mode", ["no_grad", "inference_mode"])
def test_out_under_no_grad(mode):
    """Inputs that require grad are fine when autograd is off; the result matches."""
    torch.manual_seed(SEED)
    q, k, v = (rand(2, 128, 4, 128, requires_grad=True) for _ in range(3))
    ctx = torch.no_grad if mode == "no_grad" else torch.inference_mode
    with ctx():
        ref, _ = flash_attn_func(q, k, v, causal=True)
        out = torch.empty_like(ref)
        res = flash_attn_func(q, k, v, causal=True, out=out)
    assert_written_in_place(res, out, ref)
    assert not out.requires_grad


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_dense_backward_without_out(causal):
    """The autograd functions take one more input; their backward still returns the right grads."""
    torch.manual_seed(SEED)
    b, sq, sk, h, hkv, d = 2, 192, 256, 4, 1, 128
    q = rand(b, sq, h, d, requires_grad=True)
    k, v = rand(b, sk, hkv, d, requires_grad=True), rand(b, sk, hkv, d, requires_grad=True)
    dout = rand(b, sq, h, d)
    out, _ = flash_attn_func(q, k, v, causal=causal)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    check_against_reference(
        tuple(t.flatten(0, 1) for t in (out.detach(), dq, dk, dv)),
        q.flatten(0, 1), k.flatten(0, 1), v.flatten(0, 1), dout.flatten(0, 1),
        (sq,) * b, (sk,) * b, causal, torch.bfloat16,
    )
    with torch.no_grad():
        out2 = torch.empty_like(out)
        flash_attn_func(q, k, v, causal=causal, out=out2)
    assert torch.equal(out2, out.detach())


@pytest.mark.parametrize("causal", [False, True], ids=["noncausal", "causal"])
def test_varlen_backward_without_out(causal):
    torch.manual_seed(SEED)
    lens = (129, 64, 257)
    cu = make_cu_seqlens(lens)
    q = rand(sum(lens), 4, 128, requires_grad=True)
    k, v = rand(sum(lens), 1, 128, requires_grad=True), rand(sum(lens), 1, 128, requires_grad=True)
    dout = rand(sum(lens), 4, 128)
    kw = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max(lens), max_seqlen_k=max(lens), causal=causal)
    out, _ = flash_attn_varlen_func(q, k, v, **kw)
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    check_against_reference((out.detach(), dq, dk, dv), q, k, v, dout, lens, lens, causal, torch.bfloat16)
    with torch.no_grad():
        out2 = torch.empty_like(out)
        flash_attn_varlen_func(q, k, v, **kw, out=out2)
    assert torch.equal(out2, out.detach())


# ---------------------------------------------------------------------------
# CUDA graph: a captured call with out= writes into out on every replay.
# ---------------------------------------------------------------------------


def _capture(step):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        step()
    return graph


def _refill(*tensors):
    for t in tensors:
        t.copy_(torch.randn_like(t))


@torch.no_grad()
def test_dense_cuda_graph_writes_out():
    torch.manual_seed(SEED)
    q, k, v = rand(2, 256, 4, 128), rand(2, 384, 1, 128), rand(2, 384, 1, 128)
    out = padded_out((2, 256, 4, 128), torch.bfloat16)
    graph = _capture(lambda: flash_attn_func(q, k, v, causal=True, out=out))
    for _ in range(3):
        _refill(q, k, v)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref, _ = flash_attn_func(q, k, v, causal=True)
        assert torch.equal(out, ref)


@pytest.mark.parametrize("num_splits", [1, 0])
@torch.no_grad()
def test_paged_decode_cuda_graph_writes_out(num_splits):
    """Serving decode: static page table / seqused_k buffers, new device values per replay."""
    torch.manual_seed(SEED)
    batch, page_size, per = 4, 128, 16
    n = batch * per
    k, v = rand(n, page_size, 2, 128), rand(n, page_size, 2, 128)
    table = torch.randperm(n, device="cuda").to(torch.int32).view(batch, per)
    used = torch.tensor([70, 1000, 1, 513], device="cuda", dtype=torch.int32)
    q = rand(batch, 1, 16, 128)
    kw = dict(page_table=table, seqused_k=used, causal=True, num_splits=num_splits)
    out = torch.empty(batch, 1, 16, 128, device="cuda", dtype=torch.bfloat16)
    graph = _capture(lambda: flash_attn_varlen_func(q, k, v, **kw, out=out))
    for lens in ([70, 1000, 1, 513], [2048, 5, 130, 1], [1, 1, 1, 1]):
        used.copy_(torch.tensor(lens, dtype=torch.int32))
        table.copy_(torch.randperm(n, device="cuda").to(torch.int32).view(batch, per))
        _refill(q, k, v)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref, _ = flash_attn_varlen_func(q, k, v, **kw)
        assert torch.equal(out, ref)
