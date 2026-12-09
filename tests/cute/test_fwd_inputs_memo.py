"""The forward's FwdHeuristicInputs memo (_get_fwd_config, automatic selection) and the launch's
detach() skip. The memo tests run on the CPU: _get_fwd_config only reads host values."""
from dataclasses import replace

import pytest
import torch

from flash_attn.cute import interface
from flash_attn.cute.config import PvNormalizer


def _call(**over):
    """One _get_fwd_config call with the argument set flash_attn_varlen_func passes (decode shape)."""
    t = torch.empty(1, dtype=torch.int32)
    kw = dict(
        config=None, pack_gqa=None, arch=100, num_sms=148, dtype=torch.bfloat16,
        head_dim=128, head_dim_v=128, num_heads=32, num_heads_kv=8, batch_size=8,
        total_q=8, total_k=8 * 4096, seqlen_q=1, max_seqlen_q=1, max_seqlen_k=4096,
        has_max_seqlen_q_hint=False, cu_seqlens_q=None, cu_seqlens_k=None,
        seqused_q=None, seqused_k=t, scheduler_metadata=None, page_size=None,
        block_sparse_tensors=None, causal=True, local=False,
        window_size_left=None, window_size_right=0, has_score_mod=False, has_mask_mod=False,
        has_learnable_sink=False, has_lse=True, tile_mn=None, num_splits=0,
        seqlen_k_per_split=None, requested_mma_pv_is_rs=None, requested_intra_wg_overlap=None,
        disable_scheduler_metadata=False, seqlen_k_capacity=4096, requires_grad=False,
        has_aux_scalars=False, mxfp8_path=None, pv_normalizer=PvNormalizer("rounded_p"), mla=None,
    )
    for name in ("cu_seqlens_q", "cu_seqlens_k", "seqused_q", "seqused_k"):
        if over.get(name) is True:
            over[name] = t
    kw.update(over)
    return interface._get_fwd_config(**kw)


def _uncached(monkeypatch, **over):
    with monkeypatch.context() as m:
        m.setattr(interface, "_FWD_INPUTS_MEMO_MODE", "0")
        return _call(**over)


@pytest.fixture(autouse=True)
def _fresh_memo(monkeypatch):
    monkeypatch.setattr(interface, "_FWD_INPUTS_MEMO", {})
    monkeypatch.setattr(interface, "_FWD_INPUTS_MEMO_MODE", "1")
    monkeypatch.delenv("FLASH_ATTENTION_SM100_BACKEND", raising=False)


VARIATIONS = [
    dict(batch_size=4, total_q=4, total_k=4 * 4096),
    dict(total_k=8 * 1024, max_seqlen_k=1024, seqlen_k_capacity=1024),
    dict(seqlen_k_capacity=8192),
    dict(page_size=64),
    dict(num_splits=1),
    dict(num_splits=3),
    dict(causal=False, window_size_right=None),
    dict(causal=False, local=True, window_size_left=255, window_size_right=0),
    dict(has_learnable_sink=True),
    dict(has_lse=False),
    dict(requires_grad=True),
    dict(tile_mn=(128, 128)),
    dict(pack_gqa=False),
    dict(seqused_k=None),
    dict(cu_seqlens_q=True, cu_seqlens_k=True, seqused_k=None),
    dict(num_heads=16, num_heads_kv=16),
    dict(head_dim=64, head_dim_v=64),
    dict(dtype=torch.float16),
    dict(arch=103),
    dict(num_sms=132),
    dict(has_score_mod=True),
]


@pytest.mark.parametrize("over", VARIATIONS, ids=lambda o: "-".join(map(str, o)))
def test_memo_matches_uncached_one_change_at_a_time(monkeypatch, over):
    base = _call()
    assert _call() == base  # a hit
    assert len(interface._FWD_INPUTS_MEMO) == 1
    assert _call(**over) == _uncached(monkeypatch, **over)
    assert _call(**over) == _uncached(monkeypatch, **over)  # now a hit
    assert _call() == base


@pytest.mark.parametrize("backend", ["swapab", "standard", "auto"])
def test_memo_follows_backend_env(monkeypatch, backend):
    _call()
    monkeypatch.setenv("FLASH_ATTENTION_SM100_BACKEND", backend)
    assert _call() == _uncached(monkeypatch)


def test_memo_follows_patched_2cta_default(monkeypatch):
    shape = dict(seqlen_q=4096, max_seqlen_q=4096, total_q=8 * 4096, causal=False,
                 window_size_right=None, num_splits=1, seqused_k=None)
    _call(**shape)
    monkeypatch.setattr("flash_attn.cute.utils._get_disable_2cta_default", lambda is_fwd=False: True)
    assert _call(**shape) == _uncached(monkeypatch, **shape)


def test_replaced_selector_runs_on_a_hit(monkeypatch):
    """The memo holds the inputs only: a replaced select_fwd_config is still called."""
    config, inputs = _call()
    calls = []

    def spy(inp):
        calls.append(inp)
        return replace(config, num_splits=7)

    monkeypatch.setattr(interface, "select_fwd_config", spy)
    got, got_inputs = _call()
    assert calls == [inputs] and got.num_splits == 7 and got_inputs == inputs


def test_selector_cache_clear_takes_effect(monkeypatch):
    config, inputs = _call()
    sel = interface.select_fwd_config
    with monkeypatch.context() as m:
        m.setattr(interface, "select_fwd_config", lambda inp: replace(sel(inp), num_splits=5))
        assert _call()[0].num_splits == 5
    assert _call()[0] == config


def test_check_mode_catches_a_wrong_entry(monkeypatch):
    monkeypatch.setattr(interface, "_FWD_INPUTS_MEMO_MODE", "check")
    _, inputs = _call()
    (key,) = interface._FWD_INPUTS_MEMO
    interface._FWD_INPUTS_MEMO[key] = inputs._replace(batch_size=inputs.batch_size + 1)
    with pytest.raises(AssertionError, match="fwd inputs memo mismatch"):
        _call()


def test_memo_skips_explicit_config():
    config, _ = _call()
    interface._FWD_INPUTS_MEMO.clear()
    _call(config=config)
    assert not interface._FWD_INPUTS_MEMO


def test_memo_is_bounded(monkeypatch):
    monkeypatch.setattr(interface, "_FWD_INPUTS_MEMO_MAX", 3)
    for b in range(1, 6):
        _call(batch_size=b, total_q=b, total_k=b * 4096)
        assert len(interface._FWD_INPUTS_MEMO) <= 3

# --- launch: detach() only tensors that require grad (GPU) ---

def _grad_cases():
    return ["none", "q", "kv", "qkv", "no_grad", "inference_mode", "view"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("case", _grad_cases())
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
