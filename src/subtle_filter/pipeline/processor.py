"""End-to-end CT denoising pipeline used by CLI and service workers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from subtle_filter.config import FilterConfig
from subtle_filter.core.denoise import denoise_volume
from subtle_filter.imaging_io import read_dicom_series, write_derived_series


@dataclass(frozen=True)
class ProcessingResult:
    """Summary of a completed DICOM filtering job."""

    source_dir: Path
    dest_dir: Path
    slices_processed: int
    files_written: list[Path]


def process_dicom_series(
    source_dir: str | Path,
    dest_dir: str | Path,
    config: FilterConfig | None = None,
) -> ProcessingResult:
    """Read a CT series, denoise it, and write a derived DICOM series."""

    config = config or FilterConfig()
    source = read_dicom_series(source_dir)
    denoised = denoise_volume(
        source.volume,
        window_shape=config.window_shape,
        keep_fraction=config.keep_fraction,
        backend=config.backend,
    )
    written = write_derived_series(
        source,
        denoised,
        dest_dir,
        series_suffix=config.processed_series_suffix,
    )

    return ProcessingResult(
        source_dir=Path(source_dir),
        dest_dir=Path(dest_dir),
        slices_processed=len(source.datasets),
        files_written=written,
    )
