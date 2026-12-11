import pytest

from flash_attn.cute.interface import _resolve_causal_local_window


@pytest.mark.parametrize(
    "causal,left,right,expected",
    [
        (False, -1, -1, (False, False, None, None)),
        (True, -1, -1, (True, False, None, None)),
        (False, -1, 0, (True, False, None, None)),
        (True, -1, 0, (True, False, None, None)),
        (False, None, 0, (True, False, None, None)),
        (False, -1, 3, (False, True, None, 3)),
        (False, 3, -1, (False, True, 3, None)),
        # Other negative bounds are offsets, not "unbounded".
        (False, -2, 3, (False, True, -2, 3)),
        (False, 3, -2, (False, True, 3, -2)),
        (False, 7, -8, (False, True, 7, -8)),
        (False, -2, -3, (False, True, -2, -3)),
        (False, 3, 0, (False, True, 3, 0)),
        (False, None, None, (False, False, None, None)),
    ],
)
def test_window_normalization(causal, left, right, expected):
    assert _resolve_causal_local_window(causal, left, right) == expected


@pytest.mark.parametrize("left", [-2, -100])
def test_causal_negative_left_offset_raises(left):
    with pytest.raises(ValueError, match="selects no keys"):
        _resolve_causal_local_window(True, left, None)


def test_causal_negative_left_offset_raises_with_mask_mod():
    with pytest.raises(ValueError, match="selects no keys"):
        _resolve_causal_local_window(True, -2, None, mask_mod=object())


def test_mask_mod_keeps_causal_window():
    # vLLM fork: causal / local block ranges compose with a mask_mod (the kernel applies
    # both), so the window is normalized as without one instead of being passed through.
    mask_mod = object()
    assert _resolve_causal_local_window(True, -1, 0, mask_mod) == (True, False, None, None)
    assert _resolve_causal_local_window(False, 3, -2, mask_mod) == (False, True, 3, -2)
