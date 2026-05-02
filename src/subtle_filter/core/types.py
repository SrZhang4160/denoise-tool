"""Shared core types for the denoising algorithm."""

from enum import Enum


class DenoiseBackend(str, Enum):
    """Available execution backends for the denoising algorithm."""

    NUMPY = "numpy"
    NUMBA = "numba"
