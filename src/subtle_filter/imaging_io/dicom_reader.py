"""DICOM series discovery and volume construction."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom


@dataclass(frozen=True)
class DicomSeries:
    """A validated CT DICOM series and its pixel volume."""

    datasets: list[pydicom.FileDataset]
    paths: list[Path]
    volume: np.ndarray


def read_dicom_series(source_dir: str | Path) -> DicomSeries:
    """Read one original CT DICOM series from ``source_dir``.

    Files are grouped by ``SeriesInstanceUID``. The largest eligible original
    CT series is selected, which avoids localizer/scout images in the sample
    data without requiring a site-specific naming convention.
    """

    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"source directory does not exist: {source_path}")
    if not source_path.is_dir():
        raise NotADirectoryError(f"source path is not a directory: {source_path}")

    grouped: dict[str, list[tuple[Path, pydicom.FileDataset]]] = {}
    for path in sorted(source_path.rglob("*")):
        if not path.is_file():
            continue
        try:
            dataset = pydicom.dcmread(str(path))
        except Exception:
            continue
        if not _is_original_ct(dataset):
            continue
        series_uid = str(getattr(dataset, "SeriesInstanceUID", ""))
        if not series_uid:
            continue
        grouped.setdefault(series_uid, []).append((path, dataset))

    if not grouped:
        raise ValueError(f"no original CT DICOM series found in {source_path}")

    _, selected = max(grouped.items(), key=lambda item: len(item[1]))
    selected = sorted(selected, key=lambda item: _slice_sort_key(item[1]))
    paths = [item[0] for item in selected]
    datasets = [item[1] for item in selected]
    volume = np.stack([_pixel_array_in_stored_units(ds) for ds in datasets]).astype(
        np.float32
    )

    return DicomSeries(datasets=datasets, paths=paths, volume=volume)


def _is_original_ct(dataset: pydicom.Dataset) -> bool:
    if getattr(dataset, "Modality", None) != "CT":
        return False
    if not hasattr(dataset, "PixelData"):
        return False
    image_type = [str(value).upper() for value in getattr(dataset, "ImageType", [])]
    return "ORIGINAL" in image_type and "PRIMARY" in image_type


def _slice_sort_key(dataset: pydicom.Dataset) -> tuple[float, int]:
    position = getattr(dataset, "ImagePositionPatient", None)
    if position is not None and len(position) >= 3:
        try:
            return (float(position[2]), int(getattr(dataset, "InstanceNumber", 0)))
        except (TypeError, ValueError):
            pass
    return (
        float(getattr(dataset, "SliceLocation", 0.0) or 0.0),
        int(getattr(dataset, "InstanceNumber", 0) or 0),
    )


def _pixel_array_in_stored_units(dataset: pydicom.Dataset) -> np.ndarray:
    # The prototype examples use stored numeric arrays. Keeping stored units
    # avoids changing DICOM rescale metadata during write-back.
    return dataset.pixel_array.astype(np.float32)
