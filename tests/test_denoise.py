import ast
import math
from pathlib import Path

import numpy as np
import pytest

from subtle_filter.core.denoise import denoise_volume

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CROP_FIXTURE_DIR = PROJECT_ROOT / "tests" / "fixtures" / "npy_crops"
ORIGINAL_SCRIPT = PROJECT_ROOT / "reference" / "ct_dne_alrm.py"
DEFAULT_WINDOW_SHAPE = (1, 1, 0)
DEFAULT_KEEP_FRACTION = 0.5
EQUIVALENCE_ATOL_HU = 1e-5
PARAMETER_CASES = [
    pytest.param(DEFAULT_WINDOW_SHAPE, DEFAULT_KEEP_FRACTION, id="default-3x3x1"),
    pytest.param((1, 1, 1), 0.4, id="custom-3x3x3"),
]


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


def _load_original_algorithm():
    """Load only ``dne_alrm_fast1`` from the handover script."""

    parsed = ast.parse(ORIGINAL_SCRIPT.read_text())
    executable_nodes = [
        node
        for node in parsed.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        or (isinstance(node, ast.FunctionDef) and node.name == "dne_alrm_fast1")
    ]
    module = ast.Module(body=executable_nodes, type_ignores=[])
    ast.fix_missing_locations(module)

    namespace = {}
    exec(compile(module, str(ORIGINAL_SCRIPT), "exec"), namespace)
    return namespace["dne_alrm_fast1"]


def test_denoise_matches_reference_numpy():
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    actual = denoise_volume(volume, backend="numpy")
    expected = reference_denoise(volume)
    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_denoise_matches_reference_numba_non_default_window():
    volume = np.arange(5 * 6 * 7, dtype=np.float32).reshape(5, 6, 7)
    window_shape = (1, 1, 1)
    keep_fraction = 0.4

    actual = denoise_volume(
        volume,
        window_shape=window_shape,
        keep_fraction=keep_fraction,
        backend="numba",
    )
    expected = reference_denoise(volume, window_shape, keep_fraction)

    np.testing.assert_allclose(actual, expected, atol=1e-4)


def test_denoise_rejects_invalid_volume_shape():
    with pytest.raises(ValueError):
        denoise_volume(np.zeros((5, 5), dtype=np.float32))


def test_denoise_rejects_non_finite_volume():
    volume = np.zeros((5, 5, 5), dtype=np.float32)
    volume[2, 2, 2] = np.nan

    with pytest.raises(ValueError, match="finite"):
        denoise_volume(volume)


def test_denoise_rejects_unsigned_integer_volume():
    raw_pixels = np.zeros((5, 5, 5), dtype=np.uint16)

    with pytest.raises(ValueError, match="unsigned raw pixels"):
        denoise_volume(raw_pixels)


def _challenge_case_paths():
    paths = sorted(CROP_FIXTURE_DIR.glob("*.npy"))
    if not paths or not ORIGINAL_SCRIPT.exists():
        return []
    return paths


def _comparison_metrics(expected, actual):
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    abs_diff = np.abs(diff)
    mse = float(np.mean(diff**2))
    rmse = math.sqrt(mse)
    dynamic_range = float(np.max(expected) - np.min(expected))
    psnr = math.inf if mse == 0.0 else 20.0 * math.log10(dynamic_range / rmse)
    return {
        "max_abs_error_hu": float(np.max(abs_diff)),
        "mean_abs_error_hu": float(np.mean(abs_diff)),
        "rmse_hu": rmse,
        "mse_hu2": mse,
        "psnr_db": psnr,
    }


@pytest.mark.parametrize("case_path", _challenge_case_paths(), ids=lambda path: path.stem)
@pytest.mark.parametrize("window_shape, keep_fraction", PARAMETER_CASES)
def test_refactored_algorithm_matches_original_on_challenge_cases(
    case_path,
    window_shape,
    keep_fraction,
):
    """Compare original-vs-refactor equivalence on committed challenge crop fixtures."""

    original_denoise = _load_original_algorithm()
    volume = np.load(case_path)

    original_output = original_denoise(
        volume,
        window_shape,
        keep_fraction,
    )
    refactored_output = denoise_volume(
        volume,
        window_shape=window_shape,
        keep_fraction=keep_fraction,
        backend="numba",
    )
    metrics = _comparison_metrics(original_output, refactored_output)

    assert metrics["max_abs_error_hu"] <= EQUIVALENCE_ATOL_HU, (
        f"{case_path.name} exceeded {EQUIVALENCE_ATOL_HU} HU tolerance: "
        f"{metrics}"
    )
