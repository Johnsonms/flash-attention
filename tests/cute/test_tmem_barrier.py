"""Run with compute-sanitizer --tool synccheck to check cross-role TMEM barriers."""

import math

import pytest
import torch

from flash_attn.cute import flash_attn_func

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] not in (10, 11),
    reason="SM100/SM110 TMEM allocation protocol",
)


@pytest.mark.parametrize("seqlen_q", [1, 65], ids=["q_stage1", "q_stage2"])
def test_tmem_cross_role_handoff(seqlen_q):
    torch.manual_seed(0)
    head_dim, num_heads, seqlen_k = 128, 4, 257
    q = torch.randn(
        1, seqlen_q, num_heads, head_dim, device="cuda", dtype=torch.bfloat16
    )
    k = torch.randn(1, seqlen_k, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)

    # The larger packed Q crosses the Q-stage boundary.
    out, lse = flash_attn_func(q, k, v, pack_gqa=True, num_splits=3, return_lse=True)
    q, k, v = (tensor.cpu().transpose(1, 2) for tensor in (q, k, v))
    scores = (q.double() @ k.double().transpose(-1, -2)) / math.sqrt(head_dim)
    expected = (scores.softmax(-1) @ v.double()).transpose(1, 2)
    eager = ((q @ k.transpose(-1, -2) / math.sqrt(head_dim)).softmax(-1) @ v).transpose(
        1, 2
    )
    error = (out.cpu().double() - expected).abs()
    eager_error = (eager.double() - expected).abs()
    # Allow BF16 output rounding in addition to the low-precision eager error.
    allowance = torch.finfo(out.dtype).eps * expected.abs()
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert error.mean() <= eager_error.mean() + allowance.mean()
    assert error.max() <= eager_error.max() + allowance.max()
    lse_error = (lse.cpu().double() - scores.logsumexp(-1)).abs()
    assert lse_error.max() <= head_dim * torch.finfo(torch.float32).eps * (
        1 + scores.abs().max()
    )


# The PTX spellings of a CTA barrier on ID {id}: bar.sync / bar.arrive / bar.red are the
# aligned forms; barrier[.cta].sync / .arrive are unaligned unless they carry .aligned.
_ALIGNED_BARRIER = (
    r"\b(?:bar\.(?:sync|arrive|red)|barrier(?:\.cta)?\.(?:sync|arrive|red)[.\w]*\.aligned)"
    r"[.\w]*\s+{id}\s*,"
)
_UNALIGNED_BARRIER = r"\bbarrier(?:\.cta)?\.(?:sync|arrive)(?![.\w]*\.aligned)\s+{id}\s*,"


@pytest.mark.parametrize(
    "kernel, flag, num_heads, page_size",
    [("1cta_kb64", "1", 64, 64), ("1cta", "1", 128, 128), ("2cta", "0", 64, 128)],
    ids=["1cta_kb64", "1cta", "2cta"],
)
def test_tmem_mla_handoff_unaligned(kernel, flag, num_heads, page_size, monkeypatch, tmp_path):
    """The absorbed-MLA forward kernels also hand the TMEM pointer across warp-role branches
    (MMA, softmax, epilogue), so every wait and arrival on their TmemPtr barrier must be
    unaligned. Without compute-sanitizer an aligned one still gives the right output, so this
    reads the kernel's PTX: no aligned barrier on that ID, and the unaligned waits and arrivals
    are there."""
    import re
    from unittest import mock

    import flash_attn.cute.interface as fa_interface
    from flash_attn.cute.named_barrier import NamedBarrierFwdSm100_MLA2CTA

    monkeypatch.setenv("FLASH_ATTENTION_MLA_1CTA", flag)
    # Compile afresh (not from the in-memory or disk cache), keeping the PTX.
    monkeypatch.setattr(fa_interface._flash_attn_fwd, "compile_cache", {})
    compile_options = fa_interface._compile_options
    monkeypatch.setattr(
        fa_interface,
        "_compile_options",
        lambda *args: compile_options(*args) + f" --keep-ptx --dump-dir {tmp_path}",
    )
    torch.manual_seed(0)
    batch, seqlen_k = 2, 200
    pages = batch * (seqlen_k // page_size + 1)
    q = torch.randn(batch, 1, num_heads, 64, device="cuda", dtype=torch.bfloat16)
    qv = torch.randn(batch, 1, num_heads, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(pages, page_size, 1, 64, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(pages, page_size, 1, 512, device="cuda", dtype=torch.bfloat16)
    page_table = torch.arange(pages, device="cuda", dtype=torch.int32).view(batch, -1)
    seqused_k = torch.full((batch,), seqlen_k, device="cuda", dtype=torch.int32)
    selected, select = [], fa_interface.select_mla_fwd_config

    def capture(inputs):
        selected.append(select(inputs))
        return selected[-1]

    with mock.patch.object(fa_interface, "select_mla_fwd_config", capture):
        out = fa_interface._flash_attn_fwd(
            q, k, v, qv=qv, page_table=page_table, seqused_k=seqused_k, num_splits=1
        )[0]
    assert [c.kernel for c in selected] == [kernel], selected
    assert torch.isfinite(out).all()
    ptx = [compiled.__ptx__ for compiled in fa_interface._flash_attn_fwd.compile_cache.values()]
    assert len(ptx) == 1 and ptx[0], "expected the PTX of one compiled MLA kernel"
    barrier_id = int(NamedBarrierFwdSm100_MLA2CTA.TmemPtr)
    aligned = re.findall(_ALIGNED_BARRIER.format(id=barrier_id), ptx[0])
    unaligned = re.findall(_UNALIGNED_BARRIER.format(id=barrier_id), ptx[0])
    assert not aligned, f"aligned barriers on TmemPtr ({barrier_id}): {sorted(set(aligned))}"
    # MMA, softmax and epilogue wait for the pointer; MMA waits again and the other two arrive
    # before the free.
    assert len(unaligned) >= 4, unaligned


@pytest.mark.parametrize(
    "num_heads, recompute_p, kernels",
    [
        (None, False, {"FlashAttentionBackwardSm100": 4}),
        (
            128,
            True,
            {
                "FlashAttentionSparseMLABackwardSm100": 4,
                "dQdQvGemmKernel": 2,
                "dKGemmKernel": 2,
            },
        ),
        (
            64,
            False,
            {
                "FlashAttentionSparseMLABackwardSm100": 4,
                "dQdQvGemmKernelH64": 2,
                "dKGemmKernel": 2,
            },
        ),
    ],
    ids=["dense", "sparse_mla", "sparse_mla_h64"],
)
def test_tmem_bwd_handoff_unaligned(
    num_heads, recompute_p, kernels, monkeypatch, tmp_path
):
    """The backward kernels also hand the TMEM pointer across warp-role branches, so every wait
    and arrival on their TMEM pointer barrier must be unaligned. Without compute-sanitizer an
    aligned one still gives the right output, so this reads each kernel's PTX: no aligned
    barrier on that ID, and the unaligned waits and arrivals are there (`kernels` maps a kernel
    class to how many: the dense and sparse-MLA main kernels wait in three roles and hand the
    pointer back before the free, the sparse-MLA GEMM kernels only wait, in two roles)."""
    import re

    import flash_attn.cute.interface as fa_interface
    from flash_attn.cute.named_barrier import (
        NamedBarrierBwdSm100,
        NamedBarrierBwdSm100_MLA2CTA,
    )

    # Compile the backward kernels afresh (not from the in-memory or disk cache), keeping the PTX.
    for cached in (
        "_flash_attn_bwd",
        "_flash_attn_bwd_sparse_mla",
        "_sparse_mla_dq_dqv",
        "_sparse_mla_dk",
    ):
        monkeypatch.setattr(getattr(fa_interface, cached), "compile_cache", {})
    compiled, compile_ = {}, fa_interface.cute.compile

    def compile_keep_ptx(kernel, *args, options="", **kwargs):
        options = f"{options} --keep-ptx --dump-dir {tmp_path}"
        compiled[kernel] = compile_(kernel, *args, options=options, **kwargs)
        return compiled[kernel]

    monkeypatch.setattr(fa_interface.cute, "compile", compile_keep_ptx)
    torch.manual_seed(0)
    seqlen, kw = 256, dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    if num_heads is None:
        inputs = [torch.randn(1, seqlen, 4, 128, **kw) for _ in range(3)]
        out = flash_attn_func(*inputs)
    else:
        q = torch.randn(1, seqlen, num_heads, 64, **kw)
        k = torch.randn(1, seqlen, 1, 64, **kw)
        v = torch.randn(1, seqlen, 1, 512, **kw)
        qv = torch.randn(1, seqlen, num_heads, 512, **kw)
        indices = torch.rand(1, seqlen, seqlen, device="cuda").topk(128).indices.int()
        inputs = [q, k, v, qv]
        out = flash_attn_func(
            q, k, v, qv=qv, gather_kv_indices=indices, pack_gqa=True,
            gather_bwd_recompute_p=recompute_p,
        )  # fmt: skip
    out = out[0] if isinstance(out, tuple) else out
    grads = torch.autograd.grad(out.float().sum(), inputs)
    assert all(torch.isfinite(grad).all() for grad in grads)
    barrier_ids = {
        "FlashAttentionBackwardSm100": int(NamedBarrierBwdSm100.TmemPtr),
        "FlashAttentionSparseMLABackwardSm100": int(
            NamedBarrierBwdSm100_MLA2CTA.TmemPtr
        ),
    }
    ptx = {
        type(kernel).__name__: (kernel, fn.__ptx__) for kernel, fn in compiled.items()
    }
    assert kernels.keys() <= ptx.keys(), sorted(ptx)
    for name, num_unaligned in kernels.items():
        kernel, kernel_ptx = ptx[name]
        barrier_id = barrier_ids.get(name) or kernel.tmem_alloc_sync_bar_id
        aligned = re.findall(_ALIGNED_BARRIER.format(id=barrier_id), kernel_ptx)
        unaligned = re.findall(_UNALIGNED_BARRIER.format(id=barrier_id), kernel_ptx)
        assert not aligned, (
            f"{name}: aligned barriers on ID {barrier_id}: {sorted(set(aligned))}"
        )
        assert len(unaligned) >= num_unaligned, (name, unaligned)
