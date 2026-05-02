"""DICOM series discovery, validation, and volume construction.

Input:
    ``read_dicom_series`` expects a directory containing DICOM files. 
    Files may be flat or nested in subdirectories.

Accepted images:
    Only single-frame grayscale CT slices are imported. 
    Each slice must contain PixelData and have an ImageType that includes both ORIGINAL and PRIMARY.

Ignored files:
    Non-DICOM files, unreadable files, non-CT images, derived images, 
    and images missing required study or series identifiers are skipped.

Workflow:
    source directory
        -> find readable DICOM files
        -> keep only original primary CT slices
        -> group slices by (StudyInstanceUID, SeriesInstanceUID)
        -> validate each candidate series
        -> sort slices into anatomical order
        -> convert stored pixel values to Hounsfield Units (HU)
        -> return a volume shaped as (slices, rows, columns)

Validation checks:
    A candidate series must have consistent study and series metadata, modality,
    image shape, samples per pixel, pixel spacing, unique SOP instance UIDs,
    sortable slice order, and approximately consistent anatomical spacing.

Slice ordering:
    Slices are sorted with patient-space geometry from
    ImageOrientationPatient and ImagePositionPatient when available.
    If geometry is unavailable, a unique ``InstanceNumber`` is used instead.

HU conversion:
    Stored DICOM pixel values are converted to Hounsfield Units with
    ``RescaleSlope`` and ``RescaleIntercept`` before the volume is returned.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError


@dataclass(frozen=True)
class DicomReadStats:
    """Aggregate input discovery counts for logging and job summaries."""

    files_seen: int = 0
    dicom_files_read: int = 0
    valid_original_ct_images: int = 0
    skipped_unreadable: int = 0
    skipped_non_ct: int = 0
    skipped_non_original: int = 0
    skipped_missing_metadata: int = 0
    skipped_invalid_series_files: int = 0
    invalid_series_count: int = 0
    invalid_series_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def skipped_files(self):
        return (
            self.skipped_unreadable
            + self.skipped_non_ct
            + self.skipped_non_original
            + self.skipped_missing_metadata
            + self.skipped_invalid_series_files
        )


class DicomSeries:
    """A validated CT DICOM series and its pixel volume.

    ``volume`` is normalized to Hounsfield Units (HU), not raw stored DICOM pixel units. 
    The original datasets are retained so derived-series writing can map filtered HU values back through each slice's rescale metadata.
    paths and datasets are in the same validated slice order as volume.
    """

    def __init__(self, datasets, paths, volume):
        self.datasets = datasets
        self.paths = paths
        self.volume = volume


def read_dicom_series(source_dir):
    """Read one original CT DICOM series from a directory.

    Args:
        source_dir: Directory containing flat or nested DICOM files.

    Returns:
        A ``DicomSeries`` with source datasets, source paths, and a ``float32``
        HU volume shaped as ``(slices, rows, columns)``.

    Raises:
        FileNotFoundError: If ``source_dir`` does not exist.
        NotADirectoryError: If ``source_dir`` is not a directory.
        ValueError: If no valid ORIGINAL PRIMARY CT series can be read.

    This compatibility helper expects exactly one valid input series. Use
    ``read_dicom_serieses`` for CLI-style directory processing.
    """

    serieses = read_dicom_serieses(source_dir)
    if len(serieses) != 1:
        raise ValueError(
            "multiple original CT DICOM series found; use read_dicom_serieses "
            "or process_dicom_series to process all eligible series"
        )
    return serieses[0]


def read_dicom_serieses(source_dir):
    """Read every valid original CT DICOM series from a directory."""

    return read_dicom_serieses_with_stats(source_dir)[0]


def read_dicom_serieses_with_stats(source_dir):
    """Read every valid original CT DICOM series and return discovery stats."""

    source_path = Path(source_dir)
    if not source_path.exists():
        raise FileNotFoundError(f"source directory does not exist: {source_path}")
    if not source_path.is_dir():
        raise NotADirectoryError(f"source path is not a directory: {source_path}")

    grouped = {}
    study_series_numbers = {}
    files_seen = 0
    dicom_files_read = 0
    skipped_unreadable = 0
    skipped_non_ct = 0
    skipped_non_original = 0
    skipped_missing_metadata = 0
    for path in sorted(source_path.rglob("*")):
        if not path.is_file():
            continue
        files_seen += 1
        try:
            dataset = pydicom.dcmread(str(path), stop_before_pixels=False, force=False)
        except (InvalidDicomError, PermissionError, OSError, EOFError):
            skipped_unreadable += 1
            continue
        dicom_files_read += 1

        study_uid = str(getattr(dataset, "StudyInstanceUID", "")).strip()
        series_uid = str(getattr(dataset, "SeriesInstanceUID", "")).strip()
        if study_uid:
            study_series_numbers.setdefault(study_uid, set()).add(
                _series_number_or_none(dataset)
            )

        if str(getattr(dataset, "Modality", "")).upper() != "CT":
            skipped_non_ct += 1
            continue
        if not hasattr(dataset, "PixelData"):
            skipped_non_original += 1
            continue
        if not _is_original_primary(dataset):
            skipped_non_original += 1
            continue
        if not study_uid or not series_uid:
            skipped_missing_metadata += 1
            continue
        grouped.setdefault((study_uid, series_uid), []).append((path, dataset))

    base_stats = {
        "files_seen": files_seen,
        "dicom_files_read": dicom_files_read,
        "skipped_unreadable": skipped_unreadable,
        "skipped_non_ct": skipped_non_ct,
        "skipped_non_original": skipped_non_original,
        "skipped_missing_metadata": skipped_missing_metadata,
    }
    if not grouped:
        detail = f" Skipped unreadable/non-DICOM files: {skipped_unreadable}."
        raise ValueError(f"no original CT DICOM series found in {source_path}.{detail}")

    candidates = []
    validation_errors = {}
    skipped_invalid_series_files = 0
    for key, files in grouped.items():
        try:
            ordered = _validate_and_sort_series(files)
        except ValueError as exc:
            validation_errors[key] = str(exc)
            skipped_invalid_series_files += len(files)
            continue
        candidates.append((key, ordered))

    invalid_series_reasons = {}
    for reason in validation_errors.values():
        invalid_series_reasons[reason] = invalid_series_reasons.get(reason, 0) + 1

    valid_original_ct_images = sum(len(selected) for _, selected in candidates)
    stats = DicomReadStats(
        **base_stats,
        valid_original_ct_images=valid_original_ct_images,
        skipped_invalid_series_files=skipped_invalid_series_files,
        invalid_series_count=len(validation_errors),
        invalid_series_reasons=invalid_series_reasons,
    )

    if not candidates:
        joined = "; ".join(
            f"{series_uid}: {reason}" for (_, series_uid), reason in validation_errors.items()
        )
        raise ValueError(f"no valid original CT DICOM series found: {joined}")

    serieses = []
    for (study_uid, series_uid), selected in sorted(candidates, key=lambda item: item[0]):
        paths = [item[0] for item in selected]
        datasets = [item[1] for item in selected]
        volume = np.stack(
            [_pixel_array_in_hounsfield_units(ds) for ds in datasets]
        ).astype(np.float32)

        series = DicomSeries(datasets=datasets, paths=paths, volume=volume)
        series.study_series_numbers = {
            number
            for number in study_series_numbers.get(study_uid, set())
            if number is not None
        }
        series.study_uid = study_uid
        series.series_uid = series_uid
        serieses.append(series)
    return serieses, stats


def _is_slice_order_error(reason):
    return any(
        text in reason
        for text in (
            "slice order",
            "slice spacing",
            "slice geometry",
            "anatomical slice positions",
            "ImageOrientationPatient",
        )
    )


def _is_original_ct(dataset):
    if str(getattr(dataset, "Modality", "")).upper() != "CT":
        return False
    if not hasattr(dataset, "PixelData"):
        return False
    return _is_original_primary(dataset)


def _is_original_primary(dataset):
    image_type = [str(value).upper() for value in getattr(dataset, "ImageType", [])]
    return "ORIGINAL" in image_type and "PRIMARY" in image_type


def _validate_and_sort_series(files):
    if not files:
        raise ValueError("series is empty")

    datasets = [dataset for _, dataset in files]
    _require_consistent_value(datasets, "StudyInstanceUID")
    _require_consistent_value(datasets, "SeriesInstanceUID")
    _require_consistent_value(datasets, "Modality")
    _require_consistent_shape(datasets)
    _require_consistent_pixel_spacing(datasets)
    _require_unique_sop_instance_uids(datasets)

    ordered = _sort_slices(files)
    if ordered is None:
        raise ValueError("slice order cannot be determined")

    positions = _projected_positions([dataset for _, dataset in ordered])
    if positions is not None and not _has_consistent_slice_spacing(positions):
        raise ValueError("inconsistent slice spacing")
    return ordered


def _sort_slices(files):
    ordered = _sort_by_slice_position(files)
    if ordered is not None:
        return ordered
    return _sort_by_instance_number(files)


def _require_consistent_value(datasets, keyword):
    values = {str(getattr(dataset, keyword, "")).strip() for dataset in datasets}
    if len(values) != 1 or not next(iter(values)):
        raise ValueError(f"inconsistent or missing {keyword}")


def _require_consistent_shape(datasets):
    shapes = {
        (int(getattr(dataset, "Rows", 0) or 0), int(getattr(dataset, "Columns", 0) or 0))
        for dataset in datasets
    }
    if len(shapes) != 1 or (0, 0) in shapes:
        raise ValueError("inconsistent or missing Rows/Columns")

    samples = {int(getattr(dataset, "SamplesPerPixel", 1) or 1) for dataset in datasets}
    if samples != {1}:
        raise ValueError("only single-channel CT images are supported")


def _require_consistent_pixel_spacing(datasets):
    spacings = [_float_list(getattr(dataset, "PixelSpacing", None)) for dataset in datasets]
    if any(spacing is None or len(spacing) != 2 for spacing in spacings):
        raise ValueError("missing PixelSpacing")

    first = spacings[0]
    for spacing in spacings[1:]:
        if not np.allclose(first, spacing, rtol=0.0, atol=1e-5):
            raise ValueError("inconsistent PixelSpacing")


def _require_unique_sop_instance_uids(datasets):
    uids = [str(getattr(dataset, "SOPInstanceUID", "")).strip() for dataset in datasets]
    if any(not uid for uid in uids):
        raise ValueError("missing SOPInstanceUID")
    if len(uids) != len(set(uids)):
        raise ValueError("duplicate SOPInstanceUID")


def _sort_by_slice_position(files):
    positions = _projected_positions([dataset for _, dataset in files])
    if positions is None:
        return None
    return [
        item
        for _, _, item in sorted(
            zip(
                positions,
                [
                    _instance_number(dataset) if _instance_number(dataset) is not None else 0
                    for _, dataset in files
                ],
                files,
            ),
            key=lambda value: (value[0], value[1]),
        )
    ]


def _sort_by_instance_number(files):
    instance_numbers = [_instance_number(dataset) for _, dataset in files]
    if any(number is None for number in instance_numbers):
        return None
    if len(instance_numbers) != len(set(instance_numbers)):
        return None
    return [item for _, item in sorted(zip(instance_numbers, files), key=lambda value: value[0])]


def _projected_positions(datasets):
    raw_orientations = [
        getattr(dataset, "ImageOrientationPatient", None) for dataset in datasets
    ]
    raw_positions = [
        getattr(dataset, "ImagePositionPatient", None) for dataset in datasets
    ]
    has_any_geometry = any(
        orientation is not None or position is not None
        for orientation, position in zip(raw_orientations, raw_positions)
    )
    if not has_any_geometry:
        return None

    orientations = [_float_list(orientation) for orientation in raw_orientations]
    normals = [_orientation_normal(dataset) for dataset in datasets]
    positions = [_float_list(position) for position in raw_positions]

    if any(orientation is None or len(orientation) != 6 for orientation in orientations):
        raise ValueError("incomplete slice geometry")
    if any(normal is None for normal in normals) or any(
        position is None or len(position) != 3 for position in positions
    ):
        raise ValueError("incomplete slice geometry")

    orientation = np.asarray(orientations[0], dtype=np.float64)
    for other_orientation in orientations[1:]:
        if not np.allclose(orientation, other_orientation, rtol=0.0, atol=1e-5):
            raise ValueError("inconsistent ImageOrientationPatient")

    normal = normals[0]
    for other_normal in normals[1:]:
        if not np.allclose(normal, other_normal, rtol=0.0, atol=1e-5):
            raise ValueError("inconsistent ImageOrientationPatient")

    positions = [
        float(np.dot(normal, np.asarray(position, dtype=np.float64)))
        for position in positions
    ]

    rounded = [round(position, 4) for position in positions]
    if len(rounded) != len(set(rounded)):
        raise ValueError("duplicate anatomical slice positions")
    return positions


def _orientation_normal(dataset):
    orientation = _float_list(getattr(dataset, "ImageOrientationPatient", None))
    if orientation is None or len(orientation) != 6:
        return None

    row = np.asarray(orientation[:3], dtype=np.float64)
    column = np.asarray(orientation[3:], dtype=np.float64)
    normal = np.cross(row, column)
    norm = np.linalg.norm(normal)
    if norm == 0:
        return None
    return normal / norm


def _has_consistent_slice_spacing(positions):
    if len(positions) < 3:
        return True
    diffs = np.abs(np.diff(sorted(positions)))
    diffs = diffs[diffs > 1e-6]
    if diffs.size < 2:
        return True
    expected = float(np.median(diffs))
    return bool(np.all(np.abs(diffs - expected) <= max(0.1, expected * 0.05)))


def _float_list(value):
    if value is None:
        return None
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError):
        return None


def _instance_number(dataset):
    try:
        return int(getattr(dataset, "InstanceNumber"))
    except (AttributeError, TypeError, ValueError):
        return None


def _series_number_or_none(dataset):
    try:
        return int(getattr(dataset, "SeriesNumber"))
    except (AttributeError, TypeError, ValueError):
        return None


def _pixel_array_in_hounsfield_units(dataset):
    """Return pixel data converted from stored units to Hounsfield Units."""

    slope = _rescale_slope(dataset)
    intercept = _rescale_intercept(dataset)
    return dataset.pixel_array.astype(np.float32) * slope + intercept


def _rescale_slope(dataset):
    try:
        slope = float(getattr(dataset, "RescaleSlope", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("DICOM RescaleSlope must be numeric") from exc
    if slope == 0.0:
        raise ValueError("DICOM RescaleSlope must be non-zero")
    return slope


def _rescale_intercept(dataset):
    try:
        return float(getattr(dataset, "RescaleIntercept", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("DICOM RescaleIntercept must be numeric") from exc
