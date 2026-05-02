"""DNE-ALRM CT volume denoising algorithm.

This module exposes ``denoise_volume`` for finite 3D numeric NumPy arrays in ``(z, y, x)`` order.
For CT input, raw pixels must be converted to HU before denoising and converted back to stored units when writing DICOM.
The function returns a denoised copy and does not modify the input array.

Algorithm overview:
    For each non-border voxel, the filter:
        1. Reads a local 3D window around the voxel.
        2. Uses the voxel value as the center reference.
        3. Sorts window values by absolute difference from that center value.
        4. Averages the middle-ranked values.
        5. Writes the average to the output volume.

    Border voxels are copied unchanged because they do not have a complete surrounding window.

    One 2D slice of the local window:

        [ neighbor ][ neighbor ][ neighbor ]
        [ neighbor ][  center  ][ neighbor ]
        [ neighbor ][ neighbor ][ neighbor ]

        compare to center -> sort by difference -> average middle ranks

Parameter effects:
    ``window_shape`` sets the neighborhood radius in ``(z, y, x)`` order.
    Larger windows can remove more noise, 
    but may blur small details and leave a wider unchanged border.

    ``keep_fraction`` sets how many sorted window values are averaged. 
    Smaller values use fewer middle-ranked values, 
    while larger values include more of the neighborhood and smooth more strongly.

    ``backend`` changes execution only. 
    ``"numba"`` is the faster default when available, and ``"numpy"`` is the fallback. 
    Both backends implement the same algorithm.

Validation and runtime:
    Invalid inputs raise ``TypeError`` or ``ValueError``.
    Validation checks the array type, shape, finiteness, dtype, window size,
    and whether ``keep_fraction`` keeps at least one value.

    The Numba backend parallelizes independent voxels across CPU threads.
    The NumPy backend uses sliding window view and z-chunks to limit temporary memory use.

Default behavior:
    The handover settings are ``window_shape=(1, 1, 0)`` and ``keep_fraction=0.5``.
    For the default 3x3x1 window, the code averages the
    four middle-ranked values to preserve ``ct_dne_alrm.py`` behavior.
"""

import operator
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from subtle_filter.core.types import DenoiseBackend

_MAX_NUMPY_WINDOW_ELEMENTS = 4_000_000
_DEFAULT_WINDOW_SHAPE = (1, 1, 0)
_DEFAULT_KEEP_FRACTION = 0.5


def denoise_volume(
    volume,
    window_shape=(1, 1, 0),
    keep_fraction=0.5,
    backend=DenoiseBackend.NUMBA,
):
    """Denoise a 3D CT volume.

    Args:
        volume:
            Finite numeric NumPy array with shape ``(slices, rows, columns)`` or ``(z, y, x)``.
            For CT images, pass HU values, not raw stored DICOM pixels.
            Unsigned integer arrays are rejected to avoid raw-pixel underflow during differencing.
            The input is not modified.
        window_shape: 
            Radius in ``(z, y, x)`` order. 
            The prototype's active handover settings are ``(1, 1, 0)``, 
            which means one neighboring slice above and below, one neighboring row above and below, and no neighboring columns. 
            The resulting neighborhood is ``3 x 3 x 1``.
        keep_fraction: 
            Fraction of local-window values to average after sorting by absolute difference from the center voxel. 
            Must be greater than 0 and no more than 1.
        backend: 
            ``DenoiseBackend.NUMBA`` when available, otherwise ``DenoiseBackend.NUMPY``.

    Returns:
        A denoised copy of ``volume`` with border voxels copied unchanged.

    Raises:
        TypeError: If ``volume`` is not a NumPy array.
        ValueError: If shape, numeric contents, or parameters are invalid.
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


def _validate_inputs(volume, window_shape, keep_fraction):
    if not isinstance(volume, np.ndarray):
        raise TypeError("volume must be a numpy.ndarray")
    if volume.ndim != 3:
        raise ValueError("volume must be 3-dimensional in (z, y, x) order")
    if np.issubdtype(volume.dtype, np.unsignedinteger):
        raise ValueError("volume must be HU values in a signed or floating dtype, not unsigned raw pixels")
    if not np.all(np.isfinite(volume)):
        raise ValueError("volume must contain only finite values")

    window = _coerce_window_shape(window_shape)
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


def _coerce_window_shape(window_shape):
    """Validate and normalize ``window_shape`` to integer ``(z, y, x)`` radii."""

    if isinstance(window_shape, (str, bytes)):
        raise ValueError("window_shape must contain three integer radii")

    try:
        if len(window_shape) != 3:
            raise ValueError("window_shape must contain three integer radii")
        return tuple(operator.index(radius) for radius in window_shape)
    except TypeError as exc:
        raise ValueError("window_shape must contain three integer radii") from exc


def _denoise_numpy(volume, window_shape, keep_fraction):
    out = volume.copy()
    radius_z, radius_y, radius_x = window_shape
    num_window_values = ((2 * radius_z + 1) * (2 * radius_y + 1) * (2 * radius_x + 1))
    keep_n = int(num_window_values * keep_fraction)
    start = (num_window_values - keep_n) // 2

    z_count = volume.shape[0] - 2 * radius_z
    y_count = volume.shape[1] - 2 * radius_y
    x_count = volume.shape[2] - 2 * radius_x
    z_chunk_size = _numpy_z_chunk_size(y_count, x_count, num_window_values)

    for z_start in range(0, z_count, z_chunk_size):
        z_stop = min(z_start + z_chunk_size, z_count)
        source_z_start = z_start
        source_z_stop = z_stop + 2 * radius_z

        windows = sliding_window_view(
            volume[source_z_start:source_z_stop],
            (2 * radius_z + 1, 2 * radius_y + 1, 2 * radius_x + 1),
        )
        windows = windows.reshape(z_stop - z_start, y_count, x_count, num_window_values)

        centers = volume[
            radius_z + z_start : radius_z + z_stop,
            radius_y : volume.shape[1] - radius_y,
            radius_x : volume.shape[2] - radius_x,
        ][..., np.newaxis]
        diffs = np.abs(windows - centers)
        ordered = np.argsort(diffs, axis=-1)
        selected_indices = ordered[..., start : start + keep_n]
        selected_values = np.take_along_axis(windows, selected_indices, axis=-1)
        out[
            radius_z + z_start : radius_z + z_stop,
            radius_y : volume.shape[1] - radius_y,
            radius_x : volume.shape[2] - radius_x,
        ] = selected_values.mean(axis=-1)

    return out


def _numpy_z_chunk_size(y_count, x_count, num_window_values):
    """Choose a z-chunk that bounds temporary NumPy arrays during vectorization."""

    elements_per_z = max(1, y_count * x_count * num_window_values)
    return max(1, _MAX_NUMPY_WINDOW_ELEMENTS // elements_per_z)


def _denoise_numba(volume, window_shape, keep_fraction):
    try:
        if (
            window_shape == _DEFAULT_WINDOW_SHAPE
            and keep_fraction == _DEFAULT_KEEP_FRACTION
        ):
            return _denoise_numba_default_impl(volume)
        return _denoise_numba_impl(volume, window_shape, keep_fraction)
    except NameError as exc:
        raise RuntimeError("numba backend is unavailable") from exc


try:
    from numba import njit, prange

    # Default settings use a fixed 9-value window and keep 4 values, so this
    # avoids the generic path's per-voxel dynamic window setup and argsort.
    @njit(cache=True, parallel=True)
    def _denoise_numba_default_impl(volume):
        out = volume.copy()
        z_count = volume.shape[0] - 2
        y_count = volume.shape[1] - 2
        x_count = volume.shape[2]
        voxel_count = z_count * y_count * x_count

        for linear_idx in prange(voxel_count):
            x = linear_idx % x_count
            y = 1 + (linear_idx // x_count) % y_count
            z = 1 + linear_idx // (x_count * y_count)

            center_val = volume[z, y, x]
            sorted_diffs = np.empty(9, dtype=np.float64)
            sorted_values = np.empty(9, dtype=volume.dtype)
            idx = 0

            for dz in range(-1, 2):
                for dy in range(-1, 2):
                    value = volume[z + dz, y + dy, x]
                    diff = np.abs(value - center_val)

                    insert_at = idx
                    while insert_at > 0 and diff < sorted_diffs[insert_at - 1]:
                        sorted_diffs[insert_at] = sorted_diffs[insert_at - 1]
                        sorted_values[insert_at] = sorted_values[insert_at - 1]
                        insert_at -= 1

                    sorted_diffs[insert_at] = diff
                    sorted_values[insert_at] = value
                    idx += 1

            acc = 0.0
            for i in range(2, 6):
                acc += sorted_values[i]

            out[z, y, x] = acc / 4

        return out

    @njit(cache=True, parallel=True)
    def _denoise_numba_impl(volume, window_shape, keep_fraction):
        out = volume.copy()
        radius_z, radius_y, radius_x = window_shape
        num_window_values = (
            (2 * radius_z + 1) * (2 * radius_y + 1) * (2 * radius_x + 1)
        )
        keep_n = int(num_window_values * keep_fraction)
        start = (num_window_values - keep_n) // 2

        z_count = volume.shape[0] - 2 * radius_z
        y_count = volume.shape[1] - 2 * radius_y
        x_count = volume.shape[2] - 2 * radius_x
        voxel_count = z_count * y_count * x_count

        # Each interior voxel is independent, so flattening the traversal gives
        # Numba a single parallel loop without changing the algorithm's output.
        for linear_idx in prange(voxel_count):
            x = radius_x + linear_idx % x_count
            y = radius_y + (linear_idx // x_count) % y_count
            z = radius_z + linear_idx // (x_count * y_count)

            idx = 0
            window = np.empty(num_window_values, dtype=volume.dtype)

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

    def _denoise_numba_impl(volume, window_shape, keep_fraction):
        raise NameError("numba is not installed")
