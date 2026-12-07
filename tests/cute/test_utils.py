"""Unit tests for flash_attn.cute.utils module."""

import functools
import json
import os
import subprocess
import sys

from flash_attn.cute import utils as cute_utils
from flash_attn.cute.utils import hash_callable


def with_positional_default(value):
    def inner(arg=value):
        return arg

    return inner


def with_keyword_default(value):
    def inner(*, arg=value):
        return arg

    return inner


# Factories for the captured-function tests. Module level, so a subprocess can load this file and
# build the same callables.
_MODULE_LAMBDA_A = lambda x: x + 1  # noqa: E731
_MODULE_LAMBDA_B = lambda x: x + 2  # noqa: E731


def make_lambda_closure(offset):
    shift = lambda x: x + offset  # noqa: E731

    def mask_mod(q_idx, kv_idx):
        return shift(q_idx) >= kv_idx

    return mask_mod


def make_module_lambda_closure(fn):
    def mask_mod(q_idx, kv_idx):
        return fn(q_idx) >= kv_idx

    return mask_mod


def make_self_recursive(limit):
    def helper(n):
        return helper(n - 1) if n > limit else n

    def mask_mod(q_idx, kv_idx):
        return helper(q_idx) >= kv_idx

    return mask_mod


def make_mutually_recursive(limit):
    def even(n):
        return True if n <= limit else odd(n - 1)

    def odd(n):
        return False if n <= limit else even(n - 1)

    def mask_mod(q_idx, kv_idx):
        return even(q_idx) or q_idx >= kv_idx

    return mask_mod


def make_window(window):
    def in_window(q_idx, kv_idx):
        return q_idx - kv_idx < window

    def mask_mod(q_idx, kv_idx):
        return q_idx >= kv_idx and in_window(q_idx, kv_idx)

    return mask_mod


_FACTORIES = {
    "lambda_closure": lambda: make_lambda_closure(3),
    "module_lambda": lambda: make_module_lambda_closure(_MODULE_LAMBDA_A),
    "self_recursive": lambda: make_self_recursive(0),
    "mutually_recursive": lambda: make_mutually_recursive(0),
    "window": lambda: make_window(128),
}


def _hashes():
    return {name: hash_callable(f(), set_cute_hash=False) for name, f in _FACTORIES.items()}


class TestHashCallable:
    """Tests for hash_callable function."""

    def test_returns_cute_hash_when_set_on_function(self):
        """hash_callable should return __cute_hash__ immediately when set on function."""

        def my_func():
            pass

        my_func.__cute_hash__ = "precomputed-hash-123"

        result = hash_callable(my_func)
        assert result == "precomputed-hash-123"

    def test_returns_cute_hash_from_wrapped_function(self):
        """hash_callable should check __wrapped__ for __cute_hash__."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "inner-hash-456"

        # Simulate a decorator that sets __wrapped__
        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        result = hash_callable(wrapper_func)
        assert result == "inner-hash-456"

    def test_prefers_wrapper_cute_hash_over_wrapped(self):
        """When both wrapper and wrapped have __cute_hash__, prefer wrapper."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "inner-hash"

        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        wrapper_func.__cute_hash__ = "wrapper-hash"

        result = hash_callable(wrapper_func)
        assert result == "wrapper-hash"

    def test_fallback_to_source_hashing(self):
        """hash_callable should fall back to source hashing when no __cute_hash__."""

        def my_func():
            return 42

        result = hash_callable(my_func)
        # Should return a hex string (SHA256 hash)
        assert isinstance(result, str)
        assert len(result) == 64  # SHA256 produces 64 hex chars

    def test_same_function_produces_same_hash(self):
        """Same function should produce consistent hash."""

        def my_func():
            return 42

        hash1 = hash_callable(my_func)
        hash2 = hash_callable(my_func)
        assert hash1 == hash2

    def test_different_functions_produce_different_hashes(self):
        """Different functions should produce different hashes."""

        def func_a():
            return 1

        def func_b():
            return 2

        hash_a = hash_callable(func_a)
        hash_b = hash_callable(func_b)
        assert hash_a != hash_b

    def test_fast_path_skips_expensive_hashing(self):
        """When __cute_hash__ is set, expensive operations should be skipped."""

        def my_func():
            pass

        my_func.__cute_hash__ = "fast-hash"

        # Mock at module level since we loaded it directly
        original_getsource = cute_utils.inspect.getsource
        call_tracker = {"getsource": 0, "sha256": 0}

        def tracking_getsource(*args, **kwargs):
            call_tracker["getsource"] += 1
            return original_getsource(*args, **kwargs)

        original_sha256 = cute_utils.hashlib.sha256

        def tracking_sha256(*args, **kwargs):
            call_tracker["sha256"] += 1
            return original_sha256(*args, **kwargs)

        cute_utils.inspect.getsource = tracking_getsource
        cute_utils.hashlib.sha256 = tracking_sha256
        try:
            result = hash_callable(my_func)
        finally:
            cute_utils.inspect.getsource = original_getsource
            cute_utils.hashlib.sha256 = original_sha256

        # Neither inspect.getsource nor hashlib.sha256 should be called
        assert call_tracker["getsource"] == 0, "getsource should not be called"
        assert call_tracker["sha256"] == 0, "sha256 should not be called"
        assert result == "fast-hash"

    def test_fast_path_on_wrapped_skips_expensive_hashing(self):
        """When __cute_hash__ is on __wrapped__, expensive operations should be skipped."""

        def inner_func():
            pass

        inner_func.__cute_hash__ = "wrapped-fast-hash"

        @functools.wraps(inner_func)
        def wrapper_func():
            return inner_func()

        # Mock at module level
        original_getsource = cute_utils.inspect.getsource
        call_tracker = {"getsource": 0, "sha256": 0}

        def tracking_getsource(*args, **kwargs):
            call_tracker["getsource"] += 1
            return original_getsource(*args, **kwargs)

        original_sha256 = cute_utils.hashlib.sha256

        def tracking_sha256(*args, **kwargs):
            call_tracker["sha256"] += 1
            return original_sha256(*args, **kwargs)

        cute_utils.inspect.getsource = tracking_getsource
        cute_utils.hashlib.sha256 = tracking_sha256
        try:
            result = hash_callable(wrapper_func)
        finally:
            cute_utils.inspect.getsource = original_getsource
            cute_utils.hashlib.sha256 = original_sha256

        assert call_tracker["getsource"] == 0, "getsource should not be called"
        assert call_tracker["sha256"] == 0, "sha256 should not be called"
        assert result == "wrapped-fast-hash"

    def test_vec_size_affects_hash(self):
        def mask_mod(_b, _h, q_idx, kv_idx):
            return q_idx >= kv_idx

        base_hash = hash_callable(mask_mod, set_cute_hash=False)
        mask_mod.__vec_size__ = 16
        vec16_hash = hash_callable(mask_mod, set_cute_hash=False)
        mask_mod.__vec_size__ = 32
        vec32_hash = hash_callable(mask_mod, set_cute_hash=False)

        assert base_hash != vec16_hash
        assert vec16_hash != vec32_hash

    def test_closure_values_affect_hash(self):
        """Functions with different closure values should have different hashes."""
        value1 = 10
        value2 = 20

        def make_func(val):
            def inner():
                return val

            return inner

        func1 = make_func(value1)
        func2 = make_func(value2)

        hash1 = hash_callable(func1)
        hash2 = hash_callable(func2)
        assert hash1 != hash2

    def test_positional_default_values_affect_hash(self):
        """Defaults can specialize generated callables without creating a closure."""
        func1 = with_positional_default(1)
        func1_equivalent = with_positional_default(1)
        func2 = with_positional_default(2)
        assert func1.__closure__ is None

        assert hash_callable(func1, set_cute_hash=False) == hash_callable(
            func1_equivalent, set_cute_hash=False
        )
        assert hash_callable(func1, set_cute_hash=False) != hash_callable(
            func2, set_cute_hash=False
        )

    def test_keyword_default_values_affect_hash(self):
        func1 = with_keyword_default(1)
        func1_equivalent = with_keyword_default(1)
        func2 = with_keyword_default(2)
        assert func1.__closure__ is None

        assert hash_callable(func1, set_cute_hash=False) == hash_callable(
            func1_equivalent, set_cute_hash=False
        )
        assert hash_callable(func1, set_cute_hash=False) != hash_callable(
            func2, set_cute_hash=False
        )


class TestHashCallableIntegration:
    """Integration tests for hash_callable with flash attention."""

    def test_repeated_calls_use_cached_hash(self):
        """Repeated calls with same score_mod should use cached/fast hash path."""

        def score_mod(tSrS_ssa, b_idx, h_idx, q_idx, kv_idx, aux_tensors):
            return tSrS_ssa

        # Set __cute_hash__ to simulate Inductor-generated code
        score_mod.__cute_hash__ = "inductor-generated-hash"

        original_getsource = cute_utils.inspect.getsource
        call_count = [0]  # Use list for mutable counter in nested function

        def counting_getsource(*args, **kwargs):
            call_count[0] += 1
            return original_getsource(*args, **kwargs)

        cute_utils.inspect.getsource = counting_getsource
        try:
            # Call hash_callable multiple times
            hash1 = hash_callable(score_mod)
            hash2 = hash_callable(score_mod)
            hash3 = hash_callable(score_mod)
        finally:
            cute_utils.inspect.getsource = original_getsource

        # getsource should never be called because __cute_hash__ is set
        assert call_count[0] == 0, f"getsource was called {call_count[0]} times"
        assert hash1 == hash2 == hash3 == "inductor-generated-hash"


class TestHashCallableCapturedFunctions:
    """Captured functions are keyed by their code and captured values, not their address."""

    def test_closure_over_lambda(self):
        assert hash_callable(make_lambda_closure(3), set_cute_hash=False) == hash_callable(
            make_lambda_closure(3), set_cute_hash=False
        )
        assert hash_callable(make_lambda_closure(3), set_cute_hash=False) != hash_callable(
            make_lambda_closure(4), set_cute_hash=False
        )

    def test_module_level_lambdas_are_hashed_by_code(self):
        # Module-level lambdas share the qualname "<lambda>", so a name key would collide.
        assert hash_callable(
            make_module_lambda_closure(_MODULE_LAMBDA_A), set_cute_hash=False
        ) != hash_callable(make_module_lambda_closure(_MODULE_LAMBDA_B), set_cute_hash=False)

    def test_self_recursive_helper(self):
        h = hash_callable(make_self_recursive(0), set_cute_hash=False)
        assert h == hash_callable(make_self_recursive(0), set_cute_hash=False)
        assert h != hash_callable(make_self_recursive(1), set_cute_hash=False)

    def test_mutually_recursive_helpers(self):
        h = hash_callable(make_mutually_recursive(0), set_cute_hash=False)
        assert h == hash_callable(make_mutually_recursive(0), set_cute_hash=False)
        assert h != hash_callable(make_mutually_recursive(1), set_cute_hash=False)

    def test_same_code_different_captured_constants(self):
        # Two closures with identical code must not share a compile-cache entry when a captured
        # constant differs, also when the constant sits in a captured helper.
        assert hash_callable(make_window(128), set_cute_hash=False) != hash_callable(
            make_window(256), set_cute_hash=False
        )
        assert hash_callable(make_window(128), set_cute_hash=False) == hash_callable(
            make_window(128), set_cute_hash=False
        )

    def test_keys_are_stable_across_processes(self):
        script = (
            "import importlib.util, json, sys\n"
            f"spec = importlib.util.spec_from_file_location({__name__!r}, {__file__!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            f"sys.modules[{__name__!r}] = mod\n"
            "spec.loader.exec_module(mod)\n"
            "print(json.dumps(mod._hashes()))\n"
        )
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
        out = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        ).stdout
        assert json.loads(out.strip().splitlines()[-1]) == _hashes()
