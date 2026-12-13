# SM90 SplitKV: each case asserts the split count the forward selected and that the combine ran
# exactly when it split (so a silent unsplit run cannot pass), and compares against an fp32
# PyTorch reference.
import math
import os
from contextlib import contextmanager
from unittest import mock

import cutlass
import cutlass.cute as cute
import pytest
import torch

from flash_attn.cute import interface, utils
from flash_attn.cute.config import select_fwd_config
from flash_attn.cute.interface import (
    _flash_attn_fwd,
    flash_attn_func,
    get_scheduler_metadata,
)
from flash_attn.cute.testing import is_fake_mode, maybe_fake_tensor_mode

USE_FAKE_TENSOR = os.environ.get("FLASH_ATTENTION_FAKE_TENSOR") == "1"

IS_SM90 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9
pytestmark = pytest.mark.skipif(not IS_SM90, reason="SM90 SplitKV")


@contextmanager
def selected_config():
    """Record the selected forward config and count the combine launches."""
    selected = {"combine_calls": 0}
    combine = interface._flash_attn_fwd_combine

    def capture(inputs):
        selected["inputs"] = inputs
        selected["config"] = select_fwd_config(inputs)
        return selected["config"]

    def count_combine(*args, **kwargs):
        selected["combine_calls"] += 1
        return combine(*args, **kwargs)

    count_combine.compile_cache = combine.compile_cache
    with (
        mock.patch("flash_attn.cute.interface.select_fwd_config", side_effect=capture),
        mock.patch(
            "flash_attn.cute.interface._flash_attn_fwd_combine", new=count_combine
        ),
    ):
        yield selected


def assert_split(sel, num_splits):
    assert sel["config"].num_splits == num_splits
    assert sel["combine_calls"] == (1 if num_splits > 1 else 0)


def reference(q, k, v, causal=False, window=(None, None), score_fn=None, mask=None):
    """q (b, sq, h, d), k (b, sk, hk, d), v (b, sk, hk, dv); bottom-right aligned masks."""
    b, sq, h, d = q.shape
    sk, hk = k.shape[1], k.shape[2]
    k = k.repeat_interleave(h // hk, dim=2).float()
    v = v.repeat_interleave(h // hk, dim=2).float()
    s = torch.einsum("bqhd,bkhd->bhqk", q.float(), k) / math.sqrt(d)
    if score_fn is not None:
        s = score_fn(s)
    qi = torch.arange(sq, device=q.device)[:, None] + sk - sq
    ki = torch.arange(sk, device=q.device)[None, :]
    keep = torch.ones(sq, sk, dtype=torch.bool, device=q.device)
    wl, wr = window
    if causal:
        wr = 0
    if wr is not None:
        keep &= ki <= qi + wr
    if wl is not None:
        keep &= ki >= qi - wl
    keep = keep.expand(b, h, sq, sk)
    if mask is not None:
        keep = keep & mask
    s = s.masked_fill(~keep, float("-inf"))
    p = torch.nan_to_num(torch.softmax(s, dim=-1))
    return torch.einsum("bhqk,bkhd->bqhd", p, v), torch.logsumexp(s, dim=-1)


def check(out, lse, ref_out, ref_lse, dtype):
    atol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    assert (out.float() - ref_out).abs().max().item() <= atol
    finite = torch.isfinite(ref_lse)
    assert (lse[finite] - ref_lse[finite]).abs().max().item() <= 1e-3
    # Rows with no key (no sink in these tests): LSE is -inf.
    assert torch.isneginf(lse[~finite]).all()


def rand(*shape, dtype=torch.bfloat16):
    return torch.randn(*shape, device="cuda", dtype=dtype)


@contextmanager
def poisoned_partials(num_splits):
    """Fill the fp32 partial O / LSE buffers (leading dim num_splits) with NaN when they are
    allocated, so a split that skips its write reaches the combine as NaN. Records their shapes:
    the caller asserts both were poisoned."""
    empty = torch.empty
    poisoned = []

    def nan_empty(*args, **kwargs):
        t = empty(*args, **kwargs)
        if t.dtype == torch.float32 and t.ndim >= 3 and t.shape[0] == num_splits:
            t.fill_(float("nan"))
            poisoned.append(tuple(t.shape))
        return t

    with mock.patch.object(interface.torch, "empty", new=nan_empty):
        yield poisoned


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_rejects_caller_metadata():
    """Caller-built metadata carries per-sequence split counts; the SM90 kernel splits every row
    the same way, so an explicit split is rejected."""
    cu_q = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, 4096, 8192, 12288], device="cuda", dtype=torch.int32)
    q, k, v = rand(3, 8, 128), rand(12288, 8, 128), rand(12288, 8, 128)
    varlen = dict(cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=1, max_seqlen_k=4096)
    metadata = get_scheduler_metadata(nheads=8, nheads_kv=8, headdim=128, num_splits=1, **varlen)
    with pytest.raises(ValueError, match="caller-built scheduler_metadata"):
        _flash_attn_fwd(q, k, v, scheduler_metadata=metadata, num_splits=3, **varlen)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "d,dv,h,hk,sq,sk,causal,num_splits,expected",
    [
        (128, 128, 32, 8, 1, 8448, True, 3, 3),
        (256, 256, 16, 4, 1, 8448, True, 8, 8),
        (64, 64, 8, 8, 77, 3000, False, 5, 5),
        # d != dv
        (192, 128, 16, 16, 1, 4096, True, 3, 3),
        (128, 64, 16, 4, 33, 4096, False, 4, 4),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_count_and_reference(
    dtype, d, dv, h, hk, sq, sk, causal, num_splits, expected
):
    torch.manual_seed(0)
    q, k, v = (
        rand(1, sq, h, d, dtype=dtype),
        rand(1, sk, hk, d, dtype=dtype),
        rand(1, sk, hk, dv, dtype=dtype),
    )
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, causal=causal, num_splits=num_splits, return_lse=True
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, expected)
    check(out, lse, *reference(q, k, v, causal=causal), dtype)


@pytest.mark.parametrize("qhead_per_kvhead,sq", [(3, 50), (5, 129), (6, 1)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_pack_gqa_non_dividing(qhead_per_kvhead, sq):
    """pack_gqa with a head ratio that does not divide tile_m (no TMA Q, ragged packed tail)."""
    torch.manual_seed(0)
    hk = 2
    q = rand(2, sq, hk * qhead_per_kvhead, 128)
    k, v = rand(2, 3000, hk, 128), rand(2, 3000, hk, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, causal=True, pack_gqa=True, num_splits=3, return_lse=True
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 3)
    assert sel["config"].pack_gqa
    check(out, lse, *reference(q, k, v, causal=True), torch.bfloat16)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_varlen_q_dense_k():
    """Varlen Q (cu_seqlens_q) over a dense, batched K/V with seqused_k."""
    torch.manual_seed(0)
    lens_q, lens_k = [1, 7, 3], [4000, 17, 2500]
    b, sk, h, hk = 3, 4096, 16, 4
    cu_q = torch.tensor([0] + lens_q, device="cuda").cumsum(0).int()
    q = rand(11, h, 128)
    k, v = rand(b, sk, hk, 128), rand(b, sk, hk, 128)
    seqused_k = torch.tensor(lens_k, device="cuda", dtype=torch.int32)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_q,
            max_seqlen_q=7,
            seqused_k=seqused_k,
            causal=True,
            num_splits=4,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 4)
    for i in range(b):
        a, e = cu_q[i].item(), cu_q[i + 1].item()
        ro, rl = reference(
            q[None, a:e],
            k[i : i + 1, : lens_k[i]],
            v[i : i + 1, : lens_k[i]],
            causal=True,
        )
        check(out[None, a:e], lse[:, a:e][None], ro, rl, torch.bfloat16)


@cute.jit
def _batch_bias_score(score, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
    # aux_tensors only. (aux_scalars work as cutlass numerics; a plain Python float fails to
    # compile on main, split or not.)
    batch_bias = aux_tensors[0]
    b_frag = cute.make_rmem_tensor(1, cutlass.Int32)
    b_frag.store(b_idx)
    bias_frag = cute.make_rmem_tensor(1, batch_bias.element_type)
    bias_frag[0] = batch_bias[b_frag[0]]
    return score * cute.full_like(score, cutlass.Float32(0.75)) + bias_frag.load().to(
        cutlass.Float32
    )


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_score_mod_aux():
    torch.manual_seed(0)
    b, sq, sk, h = 2, 1, 6000, 8
    q, k, v = rand(b, sq, h, 128), rand(b, sk, h, 128), rand(b, sk, h, 128)
    bias = torch.tensor([0.5, -1.0], device="cuda", dtype=torch.float32)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k,
            v,
            score_mod=_batch_bias_score,
            aux_tensors=[bias],
            num_splits=3,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 3)
    check(
        out,
        lse,
        *reference(q, k, v, score_fn=lambda s: s * 0.75 + bias.view(b, 1, 1, 1)),
        torch.bfloat16,
    )


@cute.jit
def _document_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
    doc_id = aux_tensors[0]
    m_doc = utils.scalar_to_ssa(doc_id[batch[0], head[0], m_idx[0]], cutlass.Int32)
    n_doc = utils.scalar_to_ssa(doc_id[batch[0], head[0], n_idx[0]], cutlass.Int32)
    return m_doc == n_doc


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_mask_mod_aux():
    torch.manual_seed(0)
    b, s, h = 2, 2048, 4
    q, k, v = rand(b, s, h, 128), rand(b, s, h, 128), rand(b, s, h, 128)
    doc = (
        (torch.arange(s, device="cuda") // 300)
        .int()
        .view(1, 1, s)
        .expand(b, h, s)
        .contiguous()
    )
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k,
            v,
            mask_mod=_document_mask,
            aux_tensors=[doc],
            num_splits=3,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 3)
    mask = doc[:, :, :, None] == doc[:, :, None, :]
    check(out, lse, *reference(q, k, v, mask=mask), torch.bfloat16)


@pytest.mark.parametrize(
    "sq,sk,window",
    [(300, 2000, (None, 0)), (2100, 2000, (None, 0)), (64, 4096, (100, 0))],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_empty_rows(sq, sk, window):
    """Rows with no key in some or all splits: causal with seqlen_q > seqlen_k leaves the first
    rows with no key at all (out 0, LSE -inf); a narrow window leaves most splits empty."""
    torch.manual_seed(0)
    q, k, v = rand(2, sq, 8, 128), rand(2, sk, 2, 128), rand(2, sk, 2, 128)
    wl, wr = window
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k,
            v,
            causal=wl is None,
            window_size_left=wl,
            window_size_right=wr,
            num_splits=5,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 5)
    ro, rl = reference(q, k, v, causal=wl is None, window=window)
    check(out, lse, ro, rl, torch.bfloat16)
    if sq > sk:
        assert torch.isneginf(rl[:, :, : sq - sk]).all()
        assert (out[:, : sq - sk] == 0).all()


@pytest.mark.parametrize(
    "sq,sk,h,hk,window,num_splits",
    [
        # sliding window (left only), decode and a short prefill; the window spans several splits
        (1, 8192, 16, 4, (1023, 0), 4),
        (200, 4096, 16, 4, (511, 0), 3),
        # two-sided window, not causal
        (128, 4096, 8, 8, (256, 64), 5),
        # GQA ratio 6 (pack_gqa) with a window narrower than one split
        (5, 8192, 24, 4, (300, 0), 8),
    ],
)
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_local_window(sq, sk, h, hk, window, num_splits):
    """Local windows with SplitKV: only the splits that intersect the window contribute; the
    others write -inf LSE and the combine must ignore them."""
    torch.manual_seed(0)
    q, k, v = rand(2, sq, h, 128), rand(2, sk, hk, 128), rand(2, sk, hk, 128)
    wl, wr = window
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, window_size_left=wl, window_size_right=wr, num_splits=num_splits,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, num_splits)
    check(out, lse, *reference(q, k, v, window=window), torch.bfloat16)


@pytest.mark.parametrize("page_size", [1, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_paged_local_window(page_size):
    """Paged KV with a sliding window and per-sequence lengths."""
    torch.manual_seed(0)
    b, sk, h, hk, wl = 2, 4096, 16, 2, 700
    num_pages = b * sk // page_size
    k_cache, v_cache = rand(num_pages, page_size, hk, 128), rand(num_pages, page_size, hk, 128)
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).view(b, -1)
    used_k = torch.tensor([sk, 1500], device="cuda", dtype=torch.int32)
    q = rand(b, 1, h, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k_cache, v_cache, page_table=page_table, seqused_k=used_k, causal=True,
            window_size_left=wl, window_size_right=0, num_splits=4, return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 4)
    k = k_cache[page_table.long()].flatten(1, 2)
    v = v_cache[page_table.long()].flatten(1, 2)
    for i, n in enumerate(used_k.tolist()):
        ro, rl = reference(q[i : i + 1], k[i : i + 1, :n], v[i : i + 1, :n], window=(wl, 0))
        check(out[i : i + 1], lse[i : i + 1], ro, rl, torch.bfloat16)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_seqused_q_batched():
    """Batched Q with seqused_q and no cu_seqlens_q (static split, batched O layout)."""
    torch.manual_seed(0)
    b, sq, sk, h, hk = 3, 96, 3000, 16, 4
    used_q = torch.tensor([96, 1, 40], device="cuda", dtype=torch.int32)
    q, k, v = rand(b, sq, h, 128), rand(b, sk, hk, 128), rand(b, sk, hk, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, seqused_q=used_q, causal=True, num_splits=3, return_lse=True
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 3)
    for i, n in enumerate(used_q.tolist()):
        ro, rl = reference(q[i : i + 1, :n], k[i : i + 1], v[i : i + 1], causal=True)
        check(out[i : i + 1, :n], lse[i : i + 1, :, :n], ro, rl, torch.bfloat16)


@pytest.mark.parametrize("page_size", [1, 64])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_paged(page_size):
    """Paged KV, including page size 1 (no TMA, one key per page)."""
    torch.manual_seed(0)
    b, sk, h, hk = 2, 1536, 16, 2
    num_pages = b * sk // page_size
    k_cache, v_cache = (
        rand(num_pages, page_size, hk, 128),
        rand(num_pages, page_size, hk, 128),
    )
    page_table = torch.randperm(num_pages, device="cuda", dtype=torch.int32).view(b, -1)
    used_k = torch.tensor([sk, 1000], device="cuda", dtype=torch.int32)
    q = rand(b, 1, h, 128)
    with selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q,
            k_cache,
            v_cache,
            page_table=page_table,
            seqused_k=used_k,
            causal=True,
            num_splits=4,
            return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 4)
    k = k_cache[page_table.long()].flatten(1, 2)
    v = v_cache[page_table.long()].flatten(1, 2)
    for i, n in enumerate(used_k.tolist()):
        ro, rl = reference(
            q[i : i + 1], k[i : i + 1, :n], v[i : i + 1, :n], causal=True
        )
        check(out[i : i + 1], lse[i : i + 1], ro, rl, torch.bfloat16)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_causal_batched_no_lse():
    """Dense causal prefill with batch > 1 (LPT tile scheduler) and return_lse=False."""
    torch.manual_seed(0)
    q, k, v = rand(3, 512, 8, 128), rand(3, 4096, 8, 128), rand(3, 4096, 8, 128)
    with selected_config() as sel:
        out = _flash_attn_fwd(q, k, v, causal=True, num_splits=3, return_lse=False)[0]
    if is_fake_mode():
        return
    assert_split(sel, 3)
    ro, _ = reference(q, k, v, causal=True)
    assert (out.float() - ro).abs().max().item() <= 2e-2


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_forward_backward():
    """Backward after a split forward uses the combined O and LSE: grads equal the unsplit run's
    within bf16 rounding."""
    torch.manual_seed(0)
    q, k, v = rand(2, 128, 16, 128), rand(2, 4096, 4, 128), rand(2, 4096, 4, 128)
    do = rand(2, 128, 16, 128)
    grads = {}
    for ns in (1, 3):
        qg, kg, vg = (t.detach().clone().requires_grad_() for t in (q, k, v))
        with selected_config() as sel:
            out = flash_attn_func(qg, kg, vg, causal=True, num_splits=ns)
            out = out[0] if isinstance(out, tuple) else out
        assert_split(sel, ns)
        out.backward(do)
        grads[ns] = (out.detach(), qg.grad, kg.grad, vg.grad)
    if is_fake_mode():
        return
    for a, b in zip(grads[1], grads[3]):
        assert (a.float() - b.float()).abs().max().item() <= 2e-2


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_cuda_graph():
    """A split forward (kernel + combine) captured in a CUDA graph and replayed on new inputs."""
    torch.manual_seed(0)
    q, k, v = rand(4, 1, 32, 128), rand(4, 8192, 8, 128), rand(4, 8192, 8, 128)
    with selected_config() as sel:
        _flash_attn_fwd(
            q, k, v, causal=True, num_splits=4
        )  # compile outside the capture
    if is_fake_mode():
        return
    assert_split(sel, 4)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out = _flash_attn_fwd(q, k, v, causal=True, num_splits=4)[0]
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(2):
        q.copy_(rand(*q.shape))
        k.copy_(rand(*k.shape))
        graph.replay()
        torch.cuda.synchronize()
        ref = _flash_attn_fwd(q, k, v, causal=True, num_splits=4)[0]
        assert torch.equal(out, ref)
        check_out, _ = reference(q, k, v, causal=True)
        assert (out.float() - check_out).abs().max().item() <= 2e-2


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_cuda_graph_replay_shorter_lengths():
    """A fixed split count captured at 16K context and replayed with shorter seqused_k: the
    splits past a sequence's end are empty (16 N blocks per split; 512 keys leave 7 of 8 empty)
    and the combine must ignore them."""
    torch.manual_seed(0)
    b, max_k, h, hk = 2, 16384, 32, 8
    q, k, v = rand(b, 1, h, 128), rand(b, max_k, hk, 128), rand(b, max_k, hk, 128)
    used_k = torch.full((b,), max_k, device="cuda", dtype=torch.int32)
    with selected_config() as sel:
        # Compile outside the capture, with the captured call's arguments (return_lse is in the
        # compile key).
        _flash_attn_fwd(q, k, v, seqused_k=used_k, num_splits=8, return_lse=True)
    if is_fake_mode():
        return
    assert_split(sel, 8)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
        out, lse = _flash_attn_fwd(q, k, v, seqused_k=used_k, num_splits=8, return_lse=True)[:2]
    torch.cuda.current_stream().wait_stream(stream)
    for lens in ([512, 1024], [1, 8192], [max_k, 300]):
        used_k.copy_(torch.tensor(lens, device="cuda", dtype=torch.int32))
        q.copy_(rand(*q.shape))
        graph.replay()
        torch.cuda.synchronize()
        for i, n in enumerate(lens):
            ro, rl = reference(q[i : i + 1], k[i : i + 1, :n], v[i : i + 1, :n])
            check(out[i : i + 1], lse[i : i + 1], ro, rl, torch.bfloat16)


@pytest.mark.parametrize("sq,causal", [(1, False), (100, False), (100, True)])
@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_trailing_empty_split(sq, causal):
    """5 N blocks over 4 splits: 2 blocks per split, so the last split has an empty (negative)
    block range. It must still write O = 0 and LSE = -inf over the poisoned partials."""
    torch.manual_seed(0)
    sk = 4 * 128 + 37  # 5 blocks of tile_n 128
    q, k, v = rand(2, sq, 8, 128), rand(2, sk, 2, 128), rand(2, sk, 2, 128)
    with poisoned_partials(4) as poisoned, selected_config() as sel:
        out, lse = _flash_attn_fwd(q, k, v, causal=causal, num_splits=4, return_lse=True)[:2]
    if is_fake_mode():
        return
    assert_split(sel, 4)
    assert sel["config"].tile_n == 128 and math.ceil(sk / 128) == 5
    assert sorted(map(len, poisoned)) == [4, 5]  # partial LSE (splits, b, h, sq) and O
    check(out, lse, *reference(q, k, v, causal=causal), torch.bfloat16)


@maybe_fake_tensor_mode(USE_FAKE_TENSOR)
def test_sm90_split_varlen_one_token_sequence():
    """Varlen Q and K with a 1-token sequence next to long ones: that sequence leaves all but one
    split empty."""
    torch.manual_seed(0)
    lens_q, lens_k = [5, 1, 3], [3000, 1, 1700]
    h, hk = 8, 2
    cu_q = torch.tensor([0] + lens_q, device="cuda").cumsum(0).int()
    cu_k = torch.tensor([0] + lens_k, device="cuda").cumsum(0).int()
    q = rand(sum(lens_q), h, 128)
    k, v = rand(sum(lens_k), hk, 128), rand(sum(lens_k), hk, 128)
    with poisoned_partials(6) as poisoned, selected_config() as sel:
        out, lse = _flash_attn_fwd(
            q, k, v, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=max(lens_q),
            max_seqlen_k=max(lens_k), causal=True, num_splits=6, return_lse=True,
        )[:2]
    if is_fake_mode():
        return
    assert_split(sel, 6)
    # Varlen partials: O (splits, total_q, h, d) and LSE (splits, h, total_q), both poisoned.
    assert sorted(poisoned, key=len) == [(6, h, sum(lens_q)), (6, sum(lens_q), h, 128)]
    for i in range(len(lens_q)):
        qa, qe, ka, ke = cu_q[i].item(), cu_q[i + 1].item(), cu_k[i].item(), cu_k[i + 1].item()
        ro, rl = reference(q[None, qa:qe], k[None, ka:ke], v[None, ka:ke], causal=True)
        check(out[None, qa:qe], lse[:, qa:qe][None], ro, rl, torch.bfloat16)
