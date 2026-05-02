"""Write denoised volumes as derived DICOM series."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.uid import generate_uid

from subtle_filter.imaging_io.dicom_reader import DicomSeries
from subtle_filter.imaging_io.metadata import (
    derived_series_description,
    mark_as_derived,
    new_series_uid,
    next_series_number,
)


def write_derived_series(
    source: DicomSeries,
    denoised_volume: np.ndarray,
    dest_dir: str | Path,
    series_suffix: str,
) -> list[Path]:
    """Write ``denoised_volume`` as a derived series next to source metadata."""

    if denoised_volume.shape != source.volume.shape:
        raise ValueError("denoised volume shape must match source volume shape")

    output_dir = Path(dest_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series_uid = new_series_uid()
    series_number = next_series_number(source.datasets)
    source_description = getattr(source.datasets[0], "SeriesDescription", None)
    series_description = derived_series_description(source_description, series_suffix)

    written: list[Path] = []
    for index, source_dataset in enumerate(source.datasets):
        dataset = source_dataset.copy()
        dataset.SeriesInstanceUID = series_uid
        dataset.SOPInstanceUID = generate_uid()
        dataset.SeriesNumber = series_number
        dataset.SeriesDescription = series_description
        mark_as_derived(dataset)

        pixel_data = _cast_to_source_dtype(denoised_volume[index], source_dataset)
        dataset.PixelData = pixel_data.tobytes()
        dataset.Rows, dataset.Columns = pixel_data.shape

        output_path = output_dir / f"IM{index + 1:04d}.dcm"
        dataset.save_as(str(output_path), write_like_original=False)
        written.append(output_path)

    return written


def _cast_to_source_dtype(image: np.ndarray, source_dataset) -> np.ndarray:  # type: ignore[no-untyped-def]
    source_dtype = source_dataset.pixel_array.dtype
    if np.issubdtype(source_dtype, np.integer):
        info = np.iinfo(source_dtype)
        image = np.rint(np.clip(image, info.min, info.max))
    return image.astype(source_dtype)
