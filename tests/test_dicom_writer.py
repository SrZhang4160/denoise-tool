import numpy as np
import pydicom
import pytest
from pydicom.uid import ExplicitVRLittleEndian, JPEG2000Lossless, generate_uid

from subtle_filter.imaging_io.dicom_reader import read_dicom_series, read_dicom_serieses
from subtle_filter.imaging_io.dicom_writer import write_derived_series

from tests.dicom_factory import write_test_dicom


def test_writer_creates_derived_series_metadata(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    write_test_dicom(source_dir / "slice1.dcm", np.ones((3, 3)), series_uid=series_uid, instance_number=1)
    source = read_dicom_series(source_dir)
    source_sop_uid = source.datasets[0].SOPInstanceUID
    source_media_storage_uid = source.datasets[0].file_meta.MediaStorageSOPInstanceUID

    written = write_derived_series(source, source.volume + 1, dest_dir, "DNE-ALRM denoised")

    assert len(written) == 1
    output = pydicom.dcmread(str(written[0]))
    assert output.SeriesInstanceUID != series_uid
    assert output.ImageType[0] == "DERIVED"
    assert "ORIGINAL" not in [str(value).upper() for value in output.ImageType]
    assert output.file_meta.MediaStorageSOPInstanceUID == output.SOPInstanceUID
    assert "denoised" in output.SeriesDescription
    assert output.pixel_array[0, 0] == 2
    assert source.datasets[0].SOPInstanceUID == source_sop_uid
    assert source.datasets[0].file_meta.MediaStorageSOPInstanceUID == source_media_storage_uid


def test_writer_preserves_processed_marker_in_long_series_description(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    write_test_dicom(
        source_dir / "slice1.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        series_description="A" * 64,
    )
    source = read_dicom_series(source_dir)

    written = write_derived_series(source, source.volume, dest_dir, "DNE-ALRM denoised")

    output = pydicom.dcmread(str(written[0]), stop_before_pixels=True)
    assert len(output.SeriesDescription) <= 64
    assert str(output.SeriesDescription).endswith("DNE-ALRM denoised")


def test_writer_chooses_series_number_unused_in_input_study(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    study_uid = generate_uid()
    selected_uid = generate_uid()
    other_uid = generate_uid()
    write_test_dicom(
        source_dir / "selected1.dcm",
        np.ones((3, 3)),
        study_uid=study_uid,
        series_uid=selected_uid,
        series_number=7,
        instance_number=1,
    )
    write_test_dicom(
        source_dir / "selected2.dcm",
        np.ones((3, 3)),
        study_uid=study_uid,
        series_uid=selected_uid,
        series_number=7,
        instance_number=2,
    )
    write_test_dicom(
        source_dir / "other.dcm",
        np.ones((3, 3)),
        study_uid=study_uid,
        series_uid=other_uid,
        series_number=8,
        instance_number=1,
    )
    sources = read_dicom_serieses(source_dir)
    source = next(item for item in sources if item.series_uid == selected_uid)

    written = write_derived_series(source, source.volume, dest_dir, "DNE-ALRM denoised")

    output = pydicom.dcmread(str(written[0]))
    assert int(output.SeriesNumber) == 9


def test_writer_maps_hu_volume_back_to_stored_pixels(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    write_test_dicom(
        source_dir / "slice1.dcm",
        np.array([[0, 10], [20, 30]], dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
        rescale_slope=2.0,
        rescale_intercept=-1024.0,
    )
    source = read_dicom_series(source_dir)

    written = write_derived_series(
        source,
        source.volume + 4.0,
        dest_dir,
        "DNE-ALRM denoised",
    )

    output = pydicom.dcmread(str(written[0]))
    assert float(output.RescaleSlope) == 2.0
    assert float(output.RescaleIntercept) == -1024.0
    np.testing.assert_array_equal(
        output.pixel_array,
        np.array([[2, 12], [22, 32]], dtype=np.int16),
    )


def test_writer_clips_to_bits_stored_range(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    write_test_dicom(
        source_dir / "slice1.dcm",
        np.zeros((2, 2), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
    )
    source = read_dicom_series(source_dir)
    source.datasets[0].BitsStored = 12
    source.datasets[0].HighBit = 11
    source.datasets[0].PixelRepresentation = 1
    denoised = np.full_like(source.volume, 3000.0)

    with pytest.warns(RuntimeWarning, match="clipped"):
        written = write_derived_series(source, denoised, dest_dir, "DNE-ALRM denoised")

    output = pydicom.dcmread(str(written[0]))
    assert output.BitsStored == 12
    assert output.HighBit == 11
    np.testing.assert_array_equal(
        output.pixel_array,
        np.full((2, 2), 2047, dtype=np.int16),
    )


def test_writer_outputs_uncompressed_little_endian_pixel_data(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    write_test_dicom(
        source_dir / "slice1.dcm",
        np.array([[1, 2], [3, 4]], dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
    )
    source = read_dicom_series(source_dir)
    source.datasets[0].file_meta.TransferSyntaxUID = JPEG2000Lossless

    written = write_derived_series(source, source.volume + 1, dest_dir, "DNE-ALRM denoised")

    output = pydicom.dcmread(str(written[0]))
    assert output.file_meta.TransferSyntaxUID == ExplicitVRLittleEndian
    np.testing.assert_array_equal(
        output.pixel_array,
        np.array([[2, 3], [4, 5]], dtype=np.int16),
    )


def test_writer_rejects_non_finite_output(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    write_test_dicom(
        source_dir / "slice1.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
    )
    source = read_dicom_series(source_dir)
    denoised = source.volume.copy()
    denoised[0, 1, 1] = np.nan

    with pytest.raises(ValueError, match="finite"):
        write_derived_series(source, denoised, dest_dir, "DNE-ALRM denoised")
