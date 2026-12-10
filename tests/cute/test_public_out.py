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

# Tests that run kernels; the out= validation tests below run on CPU tensors as well.
gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or USE_FAKE_TENSOR, reason="runs kernels on real GPU tensors"
)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
_MAJOR = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else None
# Paths the forward supports only on some archs (it rejects them elsewhere with an assert).
sm100_fp8 = pytest.mark.skipif(_MAJOR != 10, reason="FA4 FP8 forward is SM100-only")
sm100_mla512 = pytest.mark.skipif(
    _MAJOR not in (10, 11), reason="hdim 512 MLA (qv / shared KV) is SM100/SM110-only"
)

SEED = 20261210


def rand(*shape, dtype=torch.bfloat16, requires_grad=False, device="cuda"):
    return torch.randn(*shape, device=device, dtype=dtype, requires_grad=requires_grad)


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


@gpu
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


@gpu
@pytest.mark.parametrize("num_splits", [1, 3])
def test_dense_decode_splits_out_matches(num_splits):
    """Split-KV decode writes partials to a workspace and combines into out."""
    torch.manual_seed(SEED)
    q, k, v = rand(4, 1, 8, 128), rand(4, 4096, 2, 128), rand(4, 4096, 2, 128)
    ref, _ = flash_attn_func(q, k, v, num_splits=num_splits)
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_func(q, k, v, num_splits=num_splits, out=out), out, ref)


@gpu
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


@gpu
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


@gpu
@sm100_mla512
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


def _empty(*shape, dtype=torch.bfloat16):
    return torch.empty(*shape, device=DEV, dtype=dtype)


def _bad_out_cases():
    good = (2, 64, 4, 128)
    bf16 = torch.bfloat16
    return {
        "shape_heads": (lambda: _empty(2, 64, 2, 128), ValueError, "shape"),
        "shape_hdim": (lambda: _empty(2, 64, 4, 64), ValueError, "shape"),
        "shape_flat": (lambda: _empty(128, 4, 128), ValueError, "shape"),
        "dtype_fp16": (lambda: _empty(*good, dtype=torch.float16), ValueError, "dtype"),
        "dtype_fp32": (lambda: _empty(*good, dtype=torch.float32), ValueError, "dtype"),
        "last_dim_strided": (lambda: _empty(2, 64, 4, 256)[..., ::2], ValueError, "contiguous last"),
        "broadcast": (lambda: _empty(1, 64, 4, 128).expand(good), ValueError, "broadcast"),
        # one bf16 element past an aligned start
        "pointer_misaligned": (lambda: _empty(2 * 64 * 4 * 128 + 8).narrow(0, 1, 2 * 64 * 4 * 128).view(good), ValueError, "aligned"),
        # head stride 129 elements: padded, but not a multiple of 8 bf16 (16 bytes)
        "stride_misaligned": (lambda: _empty(2, 64, 4, 129)[..., :128], ValueError, "multiples"),
        # heads 8 elements apart with 128-element rows: aligned, non-zero strides, overlapping
        "self_overlap": (lambda: torch.as_strided(_empty(2 * 64 * 4 * 128), good, (64 * 4 * 128, 4 * 128, 8, 1)), ValueError, "overlap"),
        "requires_grad": (lambda: _empty(*good).requires_grad_(), RuntimeError, "require grad"),
        "not_a_tensor": (lambda: [0.0], TypeError, "torch.Tensor"),
    }


@pytest.mark.parametrize("case", list(_bad_out_cases()))
def test_dense_bad_out_raises(case):
    """Validation runs before any kernel, so it is checked on CPU tensors without a GPU."""
    make, exc, match = _bad_out_cases()[case]
    q, k, v = (torch.zeros(2, 64, 4, 128, device=DEV, dtype=torch.bfloat16) for _ in range(3))
    with torch.no_grad():
        with pytest.raises(exc, match=match):
            flash_attn_func(q, k, v, out=make())


def test_padded_out_accepted_by_validator():
    """A padded, aligned, non-overlapping out passes validation (the kernel tests run it)."""
    from flash_attn.cute.interface import _validate_public_out

    q, k, v = (torch.zeros(2, 64, 4, 128, dtype=torch.bfloat16) for _ in range(3))
    for out in (torch.empty(2, 64, 4, 128, dtype=torch.bfloat16),
                torch.empty(2, 64, 4, 192, dtype=torch.bfloat16)[..., :128],
                torch.empty(2, 64, 4, 128, dtype=torch.bfloat16).transpose(1, 2).contiguous().transpose(1, 2)):
        _validate_public_out(out, q, k, v, None, None, (q, k, v))


def test_shared_kv_mla_out_shape_follows_qv():
    """Shared-KV MLA (k is v, hdim 512) runs on qv: out is checked against qv's heads, not q's."""
    q = torch.zeros(2, 1, 16, 512, dtype=torch.bfloat16)
    qv = torch.zeros(2, 1, 8, 512, dtype=torch.bfloat16)
    kv = torch.zeros(2, 128, 1, 512, dtype=torch.bfloat16)
    from flash_attn.cute.interface import _validate_public_out

    _validate_public_out(torch.empty(2, 1, 8, 512, dtype=torch.bfloat16), q, kv, kv, qv, None, ())
    with pytest.raises(ValueError, match=r"expected \(2, 1, 8, 512\)"):
        _validate_public_out(torch.empty(2, 1, 16, 512, dtype=torch.bfloat16), q, kv, kv, qv, None, ())
    # q=None (varlen absorbed MLA): the shape comes from qv
    _validate_public_out(torch.empty(2, 1, 8, 512, dtype=torch.bfloat16), None, kv, kv, qv, None, ())


@pytest.mark.parametrize(
    "shape, strides",
    [
        ((2, 2, 1, 128), (1024, 256, 129, 1)),  # size-1 heads dim with a stride of 129 elements
        ((1, 1, 3, 8), (48, 2, 24, 1)),  # size-1 batch and seqlen dims, the 2 not a multiple of 8
    ],
    ids=["size1_heads", "size1_outer"],
)
def test_size1_dim_misaligned_stride_raises(shape, strides):
    """The public check and the forward's own layout check agree on size-1 dimensions."""
    from flash_attn.cute.cute_dsl_utils import validate_output_layout
    from flash_attn.cute.interface import _validate_public_out

    q = torch.zeros(shape, dtype=torch.bfloat16)
    kv = torch.zeros(shape[0], 64, shape[2], shape[3], dtype=torch.bfloat16)
    out = torch.as_strided(torch.empty(4096, dtype=torch.bfloat16), shape, strides)
    with pytest.raises(AssertionError):
        validate_output_layout(out, "out", align_bytes=16)
    with pytest.raises(ValueError, match="multiples"):
        _validate_public_out(out, q, kv, kv, None, None, ())


def test_fp8_out_dtype_is_bf16():
    from flash_attn.cute.interface import _validate_public_out

    q, k, v = (torch.zeros(2, 64, 4, 128, dtype=torch.float8_e4m3fn) for _ in range(3))
    _validate_public_out(torch.empty(2, 64, 4, 128, dtype=torch.bfloat16), q, k, v, None, None, ())
    with pytest.raises(ValueError, match="dtype"):
        _validate_public_out(torch.empty(2, 64, 4, 128, dtype=torch.float8_e4m3fn), q, k, v, None, None, ())


@pytest.mark.parametrize("alias", ["q", "k", "v", "v_partial", "page_table"])
def test_out_overlapping_an_input_raises(alias):
    """out must not share memory with an input: out=v would let CTAs read V rows that others
    have already overwritten. Validation runs before any kernel, so this runs on CPU too."""
    shape, n = (2, 64, 4, 128), 2 * 64 * 4 * 128
    buf = torch.zeros(3 * n, device=DEV, dtype=torch.bfloat16)
    q, k = (torch.zeros(shape, device=DEV, dtype=torch.bfloat16) for _ in range(2))
    v = buf[:n].view(shape)
    kw = {}
    if alias == "page_table":
        # an int32 page table placed inside out's bytes
        out = torch.empty(shape, device=DEV, dtype=torch.bfloat16)
        table = out.view(-1).view(torch.int32)[:4].view(2, 2)
        q = torch.zeros(2, 1, 4, 128, device=DEV, dtype=torch.bfloat16)
        k, v = (torch.zeros(4, 128, 4, 128, device=DEV, dtype=torch.bfloat16) for _ in range(2))
        out = out[:, :1]
        kw = dict(page_table=table, seqused_k=torch.tensor([128, 128], device=DEV, dtype=torch.int32))
        name = "an input"
    else:
        # v_partial: out starts half-way into v's bytes
        out = {"q": q, "k": k, "v": v, "v_partial": buf[n // 2 : n // 2 + n].view(shape)}[alias]
        name = alias.split("_")[0]
    fn = flash_attn_varlen_func if kw else flash_attn_func
    with torch.no_grad(), pytest.raises(ValueError, match=f"overlaps {name}"):
        fn(q, k, v, out=out, **kw)


def test_out_disjoint_views_of_one_buffer_pass_validation():
    """Views of one buffer with disjoint byte spans pass, including out right after v."""
    from flash_attn.cute.interface import _validate_public_out

    shape, n = (2, 64, 4, 128), 2 * 64 * 4 * 128
    buf = torch.zeros(4 * n, dtype=torch.bfloat16)
    q, k, v, out = (buf[i * n : (i + 1) * n].view(shape) for i in range(4))
    _validate_public_out(out, q, k, v, None, None, (q, k, v))
    # The check compares byte spans, so it is conservative: interleaved views (q and out as the
    # two head halves of one buffer) do not share elements but are rejected.
    both = torch.zeros(2, 64, 8, 128, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="overlaps q"):
        _validate_public_out(both[:, :, 4:], both[:, :, :4], k, v, None, None, ())


def test_inference_tensor_out_outside_inference_mode_raises():
    """mark_dirty would raise only after the kernel wrote into out; raise before instead."""
    q, k, v = (torch.zeros(2, 64, 4, 128, device=DEV, dtype=torch.bfloat16) for _ in range(3))
    with torch.inference_mode():
        out = torch.full((2, 64, 4, 128), float("nan"), device=DEV, dtype=torch.bfloat16)
    with torch.no_grad(), pytest.raises(RuntimeError, match="inference tensor"):
        flash_attn_func(q, k, v, out=out)
    assert out.isnan().all(), "out must be untouched"


@gpu
def test_out_on_other_device_raises():
    q, k, v = rand(2, 64, 4, 128), rand(2, 64, 4, 128), rand(2, 64, 4, 128)
    with pytest.raises(ValueError, match="cpu"):
        flash_attn_func(q, k, v, out=torch.empty(2, 64, 4, 128, dtype=torch.bfloat16))


@gpu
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


@gpu
def test_out_rejects_autograd():
    q = rand(2, 64, 4, 128, requires_grad=True)
    k, v = rand(2, 64, 4, 128), rand(2, 64, 4, 128)
    out = torch.empty(2, 64, 4, 128, device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flash_attn_func(q, k, v, out=out)
    sink = torch.zeros(4, device="cuda", dtype=torch.float32, requires_grad=True)
    with pytest.raises(RuntimeError, match="automatic differentiation"):
        flash_attn_func(q.detach(), k, v, learnable_sink=sink, out=out)
    with pytest.raises(RuntimeError, match="require grad"):
        flash_attn_func(q.detach(), k, v, out=out.clone().requires_grad_())
    with torch.no_grad(), pytest.raises(RuntimeError, match="require grad"):
        flash_attn_func(q.detach(), k, v, out=out.clone().requires_grad_())


@gpu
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


@gpu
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


@gpu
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


@gpu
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


@gpu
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


# ---------------------------------------------------------------------------
# Paths RESP-061 listed as uncovered: FP8, shared-KV MLA / q=None, whole-call empty K or Q.
# ---------------------------------------------------------------------------


@gpu
@sm100_fp8
def test_fp8_out_matches():
    torch.manual_seed(SEED)
    q, k, v = (rand(2, 256, 4, 128).to(torch.float8_e4m3fn) for _ in range(3))
    ref, _ = flash_attn_func(q, k, v, causal=True)
    assert ref.dtype == torch.bfloat16
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_func(q, k, v, causal=True, out=out), out, ref)


@gpu
@sm100_mla512
def test_shared_kv_mla_out_matches():
    """flash_attn_func with k is v (hdim 512) and no qv: q acts as qv."""
    torch.manual_seed(SEED)
    q, kv = rand(2, 1, 16, 512), rand(2, 256, 1, 512)
    ref, _ = flash_attn_func(q, kv, kv)
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_func(q, kv, kv, out=out), out, ref)


@gpu
@sm100_mla512
def test_shared_kv_mla_q_and_qv_out_matches():
    """k is v (hdim 512) with both q and a differently shaped qv: the forward runs on qv, so out
    takes qv's shape (8 heads), not q's (16)."""
    torch.manual_seed(SEED)
    q, qv, kv = rand(2, 1, 16, 512), rand(2, 1, 8, 512), rand(2, 256, 1, 512)
    ref, _ = flash_attn_func(q, kv, kv, qv=qv)
    assert ref.shape == (2, 1, 8, 512)
    out = torch.full_like(ref, float("nan"))
    assert_written_in_place(flash_attn_func(q, kv, kv, qv=qv, out=out), out, ref)


@gpu
def test_out_disjoint_slice_of_shared_buffer_matches():
    """q, k, v and out as four disjoint slices of one allocation: accepted, bitwise equal."""
    torch.manual_seed(SEED)
    buf = torch.randn(4, 2, 256, 4, 128, device="cuda", dtype=torch.bfloat16)
    q, k, v, out = buf.unbind(0)
    ref, _ = flash_attn_func(q, k, v, causal=True)
    out.fill_(float("nan"))
    assert_written_in_place(flash_attn_func(q, k, v, causal=True, out=out), out, ref)


@gpu
@pytest.mark.parametrize("num_splits", [1, 3, 0])
def test_head_major_out_matches(num_splits):
    """A head-major out, (b, h, s, d) storage transposed to (b, s, h, d): the strided epilogue
    and the split-KV combine write into it."""
    torch.manual_seed(SEED)
    sq = 1 if num_splits != 1 else 200
    q, k, v = rand(2, sq, 8, 128), rand(2, 4096, 2, 128), rand(2, 4096, 2, 128)
    ref, _ = flash_attn_func(q, k, v, num_splits=num_splits)
    out = torch.full((2, 8, sq, 128), float("nan"), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    assert_written_in_place(flash_attn_func(q, k, v, num_splits=num_splits, out=out), out, ref)


@gpu
def test_inference_tensor_out_in_inference_mode_matches():
    torch.manual_seed(SEED)
    q, k, v = rand(2, 128, 4, 128), rand(2, 128, 4, 128), rand(2, 128, 4, 128)
    ref, _ = flash_attn_func(q, k, v)
    with torch.inference_mode():
        out = torch.empty_like(ref)
        assert_written_in_place(flash_attn_func(q, k, v, out=out), out, ref)


@gpu
@sm100_mla512
def test_shared_kv_mla_q_none_paged_out_matches():
    """flash_attn_varlen_func(None, kv, kv, qv=...) over paged KV."""
    torch.manual_seed(SEED)
    lens, page_size = [70, 1000], 128
    per = max(lens) // page_size + 1
    n = len(lens) * per
    kv = rand(n, page_size, 1, 512)
    table = torch.randperm(n, device="cuda").to(torch.int32).view(len(lens), per)
    used = torch.tensor(lens, device="cuda", dtype=torch.int32)
    qv = rand(len(lens), 1, 16, 512)
    kw = dict(qv=qv, page_table=table, seqused_k=used, causal=True)
    ref, _ = flash_attn_varlen_func(None, kv, kv, **kw)
    out = torch.empty_like(ref)
    assert_written_in_place(flash_attn_varlen_func(None, kv, kv, **kw, out=out), out, ref)


@gpu
@pytest.mark.parametrize("empty", ["k", "q"])
def test_whole_call_empty_out(empty):
    """The early return for an empty K or Q zeroes and returns the caller's buffer."""
    sq, sk = (64, 0) if empty == "k" else (0, 64)
    q, k, v = rand(2, sq, 4, 128), rand(2, sk, 4, 128), rand(2, sk, 4, 128)
    out = torch.full((2, sq, 4, 128), float("nan"), device="cuda", dtype=torch.bfloat16)
    ref, _ = flash_attn_func(q, k, v)
    assert_written_in_place(flash_attn_func(q, k, v, out=out), out, ref)
    assert not out.isnan().any()


@gpu
def test_varlen_whole_call_empty_k_out():
    cu_q, cu_k = make_cu_seqlens((32, 16)), make_cu_seqlens((0, 0))
    q, k, v = rand(48, 4, 128), rand(0, 4, 128), rand(0, 4, 128)
    kw = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=32, max_seqlen_k=0)
    out = torch.full((48, 4, 128), float("nan"), device="cuda", dtype=torch.bfloat16)
    ref, _ = flash_attn_varlen_func(q, k, v, **kw)
    assert_written_in_place(flash_attn_varlen_func(q, k, v, **kw, out=out), out, ref)
    assert torch.equal(out, torch.zeros_like(out))
