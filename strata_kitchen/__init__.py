"""Standalone inference operators; importing never builds or loads CUDA code."""
from .ops import extension_available, load_extension, moe_combine_out

__all__ = ["extension_available", "load_extension", "moe_combine_out"]
