"""Write filtered volumes as derived DICOM series.

Input:
    ``write_derived_series`` expects a ``DicomSeries`` from ``read_dicom_series``
    and a filtered HU volume with the same ``(slices, rows, columns)`` shape.

Workflow:
    source DICOM series + filtered HU volume
        -> validate shape and finite values
        -> copy each source slice dataset
        -> create new derived series metadata
        -> map HU values back to stored pixel values
        -> write one DICOM file per slice

Derived series metadata:
    The output keeps the original patient, study, geometry, spacing, and
    orientation context, but receives a new ``SeriesInstanceUID``, new
    ``SOPInstanceUID`` values, a new ``SeriesNumber``, and a derived
    ``SeriesDescription``.

Pixel conversion:
    Filtered HU values are converted back with each slice's ``RescaleSlope`` and
    ``RescaleIntercept``. Integer pixel data is rounded and clipped before being
    written.
"""

from pathlib import Path
import copy
import warnings

import numpy as np
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from subtle_filter.imaging_io.metadata import (
    derived_series_description,
    mark_as_derived,
    new_series_uid,
    next_series_number,
)


def write_derived_series(
    source,
    denoised_volume,
    dest_dir,
    series_suffix,
    filename_prefix="IM",
    existing_series_numbers=None,
    series_number=None,
):
    """Write a filtered HU volume as a derived DICOM series.

    Args:
        source: Validated source ``DicomSeries``.
        denoised_volume: Filtered finite HU volume matching ``source.volume``.
        dest_dir: Directory where the new DICOM slices are written.
        series_suffix: Text added to the output ``SeriesDescription``.
        filename_prefix: Prefix used for output DICOM filenames.
        existing_series_numbers: Series numbers already used in the output study.
        series_number: Optional preselected output series number.

    Returns:
        Written file paths in source slice order.

    Raises:
        ValueError: If shape, finite-value, or rescale metadata checks fail.
    """

    if denoised_volume.shape != source.volume.shape:
        raise ValueError("denoised volume shape must match source volume shape")
    if not np.all(np.isfinite(denoised_volume)):
        raise ValueError("denoised volume must contain only finite values")

    output_dir = Path(dest_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    series_uid = new_series_uid()
    if series_number is None:
        series_number = next_series_number(
            source.datasets,
            existing_numbers=existing_series_numbers
            or getattr(source, "study_series_numbers", None),
        )
    source_description = getattr(source.datasets[0], "SeriesDescription", None)
    series_description = derived_series_description(source_description, series_suffix)

    written = []
    for index, source_dataset in enumerate(source.datasets):
        dataset = copy.deepcopy(source_dataset)
        dataset.SeriesInstanceUID = series_uid
        dataset.SOPInstanceUID = generate_uid()
        dataset.file_meta.MediaStorageSOPInstanceUID = dataset.SOPInstanceUID
        dataset.SeriesNumber = series_number
        dataset.SeriesDescription = series_description
        dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        mark_as_derived(dataset)

        pixel_data = _cast_to_source_dtype(denoised_volume[index], source_dataset)
        dataset.PixelData = _little_endian_pixel_bytes(pixel_data)
        dataset.Rows, dataset.Columns = pixel_data.shape

        output_path = output_dir / f"{filename_prefix}{index + 1:04d}.dcm"
        _save_as_file_format(dataset, output_path)
        written.append(output_path)

    return written


def _save_as_file_format(dataset, output_path):
    try:
        dataset.save_as(str(output_path), enforce_file_format=True)
    except TypeError as exc:
        if "enforce_file_format" not in str(exc):
            raise
        dataset.save_as(str(output_path), write_like_original=False)


def _cast_to_source_dtype(image, source_dataset):
    """Map a HU image back to the source slice's stored pixel representation."""

    slope = _rescale_slope(source_dataset)
    intercept = _rescale_intercept(source_dataset)
    stored_values = (image - intercept) / slope

    source_dtype = _pixel_dtype(source_dataset)
    minimum, maximum = _stored_pixel_range(source_dataset)
    rounded_values = np.rint(stored_values)
    clipped_mask = (rounded_values < minimum) | (rounded_values > maximum)
    clipped_count = int(np.count_nonzero(clipped_mask))
    if clipped_count:
        warnings.warn(
            "DICOM pixel values clipped to the stored pixel range "
            f"[{minimum}, {maximum}] for {clipped_count} of {image.size} pixels",
            RuntimeWarning,
            stacklevel=3,
        )
    clipped_values = np.clip(rounded_values, minimum, maximum)
    return clipped_values.astype(source_dtype)


def _little_endian_pixel_bytes(pixel_data):
    little_endian_dtype = pixel_data.dtype.newbyteorder("<")
    little_endian_pixels = pixel_data.astype(little_endian_dtype, copy=False)
    return np.ascontiguousarray(little_endian_pixels).tobytes()


def _pixel_dtype(source_dataset):
    bits_allocated = _integer_dicom_tag(source_dataset, "BitsAllocated")
    pixel_representation = _pixel_representation(source_dataset)

    if bits_allocated == 8:
        return np.int8 if pixel_representation else np.uint8
    if bits_allocated == 16:
        return np.int16 if pixel_representation else np.uint16
    if bits_allocated == 32:
        return np.int32 if pixel_representation else np.uint32
    raise ValueError("DICOM BitsAllocated must be 8, 16, or 32")


def _stored_pixel_range(source_dataset):
    bits_allocated = _integer_dicom_tag(source_dataset, "BitsAllocated")
    bits_stored = _integer_dicom_tag(source_dataset, "BitsStored")
    high_bit = _integer_dicom_tag(source_dataset, "HighBit")
    pixel_representation = _pixel_representation(source_dataset)

    if bits_stored <= 0 or bits_stored > bits_allocated:
        raise ValueError("DICOM BitsStored must be between 1 and BitsAllocated")
    if high_bit != bits_stored - 1:
        raise ValueError("DICOM HighBit must equal BitsStored - 1")
    if pixel_representation:
        return -(2 ** (bits_stored - 1)), 2 ** (bits_stored - 1) - 1
    return 0, 2**bits_stored - 1


def _pixel_representation(source_dataset):
    pixel_representation = _integer_dicom_tag(source_dataset, "PixelRepresentation")
    if pixel_representation not in (0, 1):
        raise ValueError("DICOM PixelRepresentation must be 0 or 1")
    return pixel_representation


def _integer_dicom_tag(source_dataset, name):
    try:
        value = int(getattr(source_dataset, name))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(f"DICOM {name} must be an integer") from exc
    return value


def _rescale_slope(source_dataset):
    try:
        slope = float(getattr(source_dataset, "RescaleSlope", 1.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("DICOM RescaleSlope must be numeric") from exc
    if slope == 0.0:
        raise ValueError("DICOM RescaleSlope must be non-zero")
    return slope


def _rescale_intercept(source_dataset):
    try:
        return float(getattr(source_dataset, "RescaleIntercept", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError("DICOM RescaleIntercept must be numeric") from exc
