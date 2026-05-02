"""Pure CT volume denoising algorithm.

The implementation preserves the behavior of the prototype in
``ct_dne_alrm.py`` while removing hardcoded paths and script side effects.
For each non-border voxel, a local window is sorted by absolute difference
from the center voxel. A middle-ranked subset is averaged and written to the
output volume. Border voxels are copied unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Tuple

import numpy as np

from subtle_filter.core.types import DenoiseBackend

WindowShape = Tuple[int, int, int]


def denoise_volume(
    volume: np.ndarray,
    window_shape: Sequence[int] = (1, 1, 0),
    keep_fraction: float = 0.5,
    backend: DenoiseBackend | str = DenoiseBackend.NUMBA,
) -> np.ndarray:
    """Denoise a 3D CT volume.

    Args:
        volume: Input volume with shape ``(slices, rows, columns)``.
        window_shape: Radius in ``(z, y, x)`` order. The prototype's active
            defaults use ``(1, 1, 0)``, a 3x3 in-plane filter.
        keep_fraction: Fraction of local-window values to average after
            sorting by absolute difference from the center voxel.
        backend: ``"numba"`` when available, otherwise ``"numpy"``.

    Returns:
        A denoised copy of ``volume``.

    Raises:
        ValueError: If parameters are invalid.
    """

    validated_window = _validate_inputs(volume, window_shape, keep_fraction)
    backend = backend if isinstance(backend, DenoiseBackend) else DenoiseBackend(str(backend))

    if backend is DenoiseBackend.NUMBA:
        try:
            return _denoise_numba(volume, validated_window, keep_fraction)
        except RuntimeError:
            # Numba is an acceleration detail, not a semantic dependency.
            return _denoise_numpy(volume, validated_window, keep_fraction)

    return _denoise_numpy(volume, validated_window, keep_fraction)


def _validate_inputs(
    volume: np.ndarray,
    window_shape: Sequence[int],
    keep_fraction: float,
) -> WindowShape:
    if not isinstance(volume, np.ndarray):
        raise TypeError("volume must be a numpy.ndarray")
    if volume.ndim != 3:
        raise ValueError("volume must be 3-dimensional in (z, y, x) order")
    if len(window_shape) != 3:
        raise ValueError("window_shape must contain three integer radii")

    window = tuple(int(radius) for radius in window_shape)
    if any(radius < 0 for radius in window):
        raise ValueError("window_shape radii must be non-negative")
    if any(2 * radius >= size for radius, size in zip(window, volume.shape)):
        raise ValueError("window_shape is too large for the input volume")
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in the interval (0, 1]")

    num_window_values = np.prod([2 * radius + 1 for radius in window])
    keep_n = int(num_window_values * keep_fraction)
    if keep_n < 1:
        raise ValueError("keep_fraction keeps zero values for this window")

    return window


def _denoise_numpy(
    volume: np.ndarray,
    window_shape: WindowShape,
    keep_fraction: float,
) -> np.ndarray:
    out = volume.copy()
    radius_z, radius_y, radius_x = window_shape
    num_window_values = (
        (2 * radius_z + 1) * (2 * radius_y + 1) * (2 * radius_x + 1)
    )
    keep_n = int(num_window_values * keep_fraction)
    start = (num_window_values - keep_n) // 2

    for x in range(radius_x, volume.shape[2] - radius_x):
        for y in range(radius_y, volume.shape[1] - radius_y):
            for z in range(radius_z, volume.shape[0] - radius_z):
                window = volume[
                    z - radius_z : z + radius_z + 1,
                    y - radius_y : y + radius_y + 1,
                    x - radius_x : x + radius_x + 1,
                ].ravel()
                diffs = np.abs(window - volume[z, y, x])
                ordered = np.argsort(diffs)
                out[z, y, x] = window[ordered[start : start + keep_n]].mean()

    return out


def _denoise_numba(
    volume: np.ndarray,
    window_shape: WindowShape,
    keep_fraction: float,
) -> np.ndarray:
    try:
        return _denoise_numba_impl(volume, window_shape, keep_fraction)
    except NameError as exc:
        raise RuntimeError("numba backend is unavailable") from exc


try:
    from numba import njit

    @njit(cache=True)
    def _denoise_numba_impl(volume, window_shape, keep_fraction):  # type: ignore[no-untyped-def]
        out = volume.copy()
        radius_z, radius_y, radius_x = window_shape
        num_window_values = (
            (2 * radius_z + 1) * (2 * radius_y + 1) * (2 * radius_x + 1)
        )
        keep_n = int(num_window_values * keep_fraction)
        start = (num_window_values - keep_n) // 2

        for x in range(radius_x, volume.shape[2] - radius_x):
            for y in range(radius_y, volume.shape[1] - radius_y):
                for z in range(radius_z, volume.shape[0] - radius_z):
                    idx = 0
                    window = np.zeros(num_window_values, dtype=volume.dtype)

                    for dz in range(-radius_z, radius_z + 1):
                        for dy in range(-radius_y, radius_y + 1):
                            for dx in range(-radius_x, radius_x + 1):
                                window[idx] = volume[z + dz, y + dy, x + dx]
                                idx += 1

                    center_val = volume[z, y, x]
                    diffs = np.abs(window - center_val)
                    ordered = np.argsort(diffs)

                    acc = 0.0
                    for i in range(start, start + keep_n):
                        acc += window[ordered[i]]

                    out[z, y, x] = acc / keep_n

        return out

except ImportError:

    def _denoise_numba_impl(volume, window_shape, keep_fraction):  # type: ignore[no-untyped-def]
        raise NameError("numba is not installed")
