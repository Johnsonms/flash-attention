"""Flash Attention CUTE (CUDA Template Engine) implementation."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("fa4")
except PackageNotFoundError:
    __version__ = "0.0.0"

# Kernels here write `if const_expr(a) and <dynamic>:`. QuACK folds the leading const_expr
# of such tests only in packages that opt in, and only from quack-kernels 0.6.2 on.
__quack_mixed_constexpr_if__ = True

from .interface import (
    BlockScales,
    TensorwiseScales,
    flash_attn_func,
    flash_attn_varlen_func,
)

__all__ = [
    "BlockScales",
    "TensorwiseScales",
    "flash_attn_func",
    "flash_attn_varlen_func",
]
