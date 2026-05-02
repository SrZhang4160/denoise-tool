import numpy as np
import pytest

from subtle_filter.core.denoise import denoise_volume


def reference_denoise(volume, window_shape=(1, 1, 0), keep_fraction=0.5):
    out = volume.copy()
    rz, ry, rx = window_shape
    num_window = (2 * rz + 1) * (2 * ry + 1) * (2 * rx + 1)
    keep_n = int(num_window * keep_fraction)
    start = (num_window - keep_n) // 2
    for x in range(rx, volume.shape[2] - rx):
        for y in range(ry, volume.shape[1] - ry):
            for z in range(rz, volume.shape[0] - rz):
                window = volume[
                    z - rz : z + rz + 1,
                    y - ry : y + ry + 1,
                    x - rx : x + rx + 1,
                ].ravel()
                diffs = np.abs(window - volume[z, y, x])
                ordered = np.argsort(diffs)
                out[z, y, x] = window[ordered[start : start + keep_n]].mean()
    return out


def test_denoise_matches_reference_numpy():
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    actual = denoise_volume(volume, backend="numpy")
    expected = reference_denoise(volume)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_denoise_rejects_invalid_volume_shape():
    with pytest.raises(ValueError):
        denoise_volume(np.zeros((5, 5), dtype=np.float32))
