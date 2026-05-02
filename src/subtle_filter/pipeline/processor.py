"""End-to-end CT denoising pipeline used by CLI and service workers."""

from dataclasses import dataclass, field, replace
from pathlib import Path

from subtle_filter.config import FilterConfig
from subtle_filter.core.denoise import denoise_volume
from subtle_filter.imaging_io import (
    DicomReadStats,
    read_dicom_serieses_with_stats,
    write_derived_series,
)
from subtle_filter.imaging_io.metadata import next_series_number


@dataclass(frozen=True)
class ProcessingResult:
    """Summary of a completed DICOM filtering job."""

    source_dir: Path
    dest_dir: Path
    slices_processed: int
    files_written: list[Path]
    series_processed: int = 0
    stats: DicomReadStats = field(default_factory=DicomReadStats)


def process_dicom_series(
    source_dir: str | Path,
    dest_dir: str | Path,
    config: FilterConfig | None = None,
) -> ProcessingResult:
    """Read CT series, denoise them, and write derived DICOM series."""

    config = config or FilterConfig()
    sources, stats = read_dicom_serieses_with_stats(source_dir)
    written = []
    slices_processed = 0
    series_processed = 0
    used_series_numbers_by_study = {}
    skipped_reasons: dict[str, int] = {}
    skipped_files = 0
    for source in sources:
        skip_reason = _unsupported_filter_reason(source.volume.shape, config.window_shape)
        if skip_reason:
            skipped_reasons[skip_reason] = skipped_reasons.get(skip_reason, 0) + 1
            skipped_files += len(source.datasets)
            continue

        denoised = denoise_volume(
            source.volume,
            window_shape=config.window_shape,
            keep_fraction=config.keep_fraction,
            backend=config.backend,
        )
        study_uid = str(source.datasets[0].StudyInstanceUID)
        used_series_numbers = used_series_numbers_by_study.setdefault(
            study_uid,
            set(getattr(source, "study_series_numbers", set())),
        )
        series_number = next_series_number(
            source.datasets,
            existing_numbers=used_series_numbers,
        )
        series_written = write_derived_series(
            source,
            denoised,
            dest_dir,
            series_suffix=config.processed_series_suffix,
            filename_prefix=f"S{series_processed + 1:03d}_IM",
            series_number=series_number,
        )
        used_series_numbers.add(series_number)
        written.extend(series_written)
        slices_processed += len(source.datasets)
        series_processed += 1

    if skipped_files:
        stats = _record_skipped_series(stats, skipped_files, skipped_reasons)
    if not written:
        raise ValueError(
            "no original CT DICOM series can be processed with "
            f"window_shape={config.window_shape}"
        )

    return ProcessingResult(
        source_dir=Path(source_dir),
        dest_dir=Path(dest_dir),
        slices_processed=slices_processed,
        files_written=written,
        series_processed=series_processed,
        stats=stats,
    )


def _unsupported_filter_reason(
    volume_shape: tuple[int, int, int],
    window_shape: tuple[int, int, int],
) -> str | None:
    """Return a skip reason when a series is too small for the filter window."""

    if any(2 * radius >= size for radius, size in zip(window_shape, volume_shape)):
        return "filter window larger than series shape"
    return None


def _record_skipped_series(
    stats: DicomReadStats,
    skipped_files: int,
    skipped_reasons: dict[str, int],
) -> DicomReadStats:
    reasons = dict(stats.invalid_series_reasons)
    for reason, count in skipped_reasons.items():
        reasons[reason] = reasons.get(reason, 0) + count

    return replace(
        stats,
        skipped_invalid_series_files=stats.skipped_invalid_series_files + skipped_files,
        invalid_series_count=stats.invalid_series_count + sum(skipped_reasons.values()),
        invalid_series_reasons=reasons,
    )
