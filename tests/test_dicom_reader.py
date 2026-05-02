import numpy as np
import pydicom
import pytest
from pydicom.uid import generate_uid

from subtle_filter.imaging_io.dicom_reader import (
    read_dicom_series,
    read_dicom_serieses_with_stats,
)

from tests.dicom_factory import save_test_dataset, write_test_dicom


def test_reader_selects_original_ct_series(tmp_path):
    series_uid = generate_uid()
    write_test_dicom(tmp_path / "slice2.dcm", np.ones((3, 3)), series_uid=series_uid, instance_number=2)
    write_test_dicom(tmp_path / "slice1.dcm", np.zeros((3, 3)), series_uid=series_uid, instance_number=1)
    write_test_dicom(
        tmp_path / "derived.dcm",
        np.full((3, 3), 9),
        series_uid=generate_uid(),
        instance_number=1,
        image_type=["DERIVED", "SECONDARY"],
    )

    series = read_dicom_series(tmp_path)

    assert series.volume.shape == (2, 3, 3)
    assert series.volume[0, 0, 0] == 0
    assert series.volume[1, 0, 0] == 1


def test_reader_converts_stored_pixels_to_hounsfield_units(tmp_path):
    series_uid = generate_uid()
    write_test_dicom(
        tmp_path / "slice1.dcm",
        np.array([[0, 10], [20, 30]], dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
        rescale_slope=2.0,
        rescale_intercept=-1024.0,
    )

    series = read_dicom_series(tmp_path)

    expected = np.array([[-1024, -1004], [-984, -964]], dtype=np.float32)
    np.testing.assert_allclose(series.volume[0], expected)


def test_reader_rejects_non_ct_and_missing_original_images(tmp_path):
    write_test_dicom(
        tmp_path / "mr.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        modality="MR",
    )

    with pytest.raises(ValueError, match="no original CT"):
        read_dicom_series(tmp_path)


def test_reader_rejects_inconsistent_pixel_spacing(tmp_path):
    series_uid = generate_uid()
    write_test_dicom(
        tmp_path / "slice1.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
        pixel_spacing=(1.0, 1.0),
    )
    write_test_dicom(
        tmp_path / "slice2.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=series_uid,
        instance_number=2,
        pixel_spacing=(1.0, 1.5),
    )

    with pytest.raises(ValueError, match="inconsistent PixelSpacing"):
        read_dicom_series(tmp_path)


def test_reader_sorts_oblique_series_by_orientation_normal(tmp_path):
    series_uid = generate_uid()
    orientation = (1, 0, 0, 0, 0, 1)
    write_test_dicom(
        tmp_path / "last.dcm",
        np.full((3, 3), 3, dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
        image_orientation_patient=orientation,
        image_position_patient=[0, 3, 0],
    )
    write_test_dicom(
        tmp_path / "first.dcm",
        np.full((3, 3), 1, dtype=np.int16),
        series_uid=series_uid,
        instance_number=2,
        image_orientation_patient=orientation,
        image_position_patient=[0, 1, 0],
    )
    write_test_dicom(
        tmp_path / "middle.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        series_uid=series_uid,
        instance_number=3,
        image_orientation_patient=orientation,
        image_position_patient=[0, 2, 0],
    )

    series = read_dicom_series(tmp_path)

    assert [int(image[0, 0]) for image in series.volume] == [3, 2, 1]


def test_reader_falls_back_to_instance_number_without_slice_position(tmp_path):
    series_uid = generate_uid()
    first_path = write_test_dicom(
        tmp_path / "first.dcm",
        np.full((3, 3), 1, dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
    )
    second_path = write_test_dicom(
        tmp_path / "second.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        series_uid=series_uid,
        instance_number=2,
    )
    for path in (first_path, second_path):
        dataset = pydicom.dcmread(str(path))
        del dataset.ImagePositionPatient
        del dataset.ImageOrientationPatient
        save_test_dataset(dataset, path)

    series = read_dicom_series(tmp_path)

    assert [int(image[0, 0]) for image in series.volume] == [1, 2]


def test_reader_rejects_partial_slice_geometry(tmp_path):
    series_uid = generate_uid()
    write_test_dicom(
        tmp_path / "slice1.dcm",
        np.full((3, 3), 1, dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
    )
    second_path = write_test_dicom(
        tmp_path / "slice2.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        series_uid=series_uid,
        instance_number=2,
    )
    dataset = pydicom.dcmread(str(second_path))
    del dataset.ImagePositionPatient
    save_test_dataset(dataset, second_path)

    with pytest.raises(ValueError, match="incomplete slice geometry"):
        read_dicom_series(tmp_path)


def test_reader_rejects_inconsistent_slice_orientation(tmp_path):
    series_uid = generate_uid()
    write_test_dicom(
        tmp_path / "slice1.dcm",
        np.full((3, 3), 1, dtype=np.int16),
        series_uid=series_uid,
        instance_number=1,
        image_orientation_patient=(1, 0, 0, 0, 1, 0),
    )
    write_test_dicom(
        tmp_path / "slice2.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        series_uid=series_uid,
        instance_number=2,
        image_orientation_patient=(0, 1, 0, -1, 0, 0),
    )

    with pytest.raises(ValueError, match="inconsistent ImageOrientationPatient"):
        read_dicom_series(tmp_path)


def test_reader_counts_invalid_series_and_keeps_valid_series(tmp_path):
    invalid_uid = generate_uid()
    valid_uid = generate_uid()
    write_test_dicom(
        tmp_path / "invalid1.dcm",
        np.full((3, 3), 1, dtype=np.int16),
        series_uid=invalid_uid,
        instance_number=1,
    )
    invalid_path = write_test_dicom(
        tmp_path / "invalid2.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        series_uid=invalid_uid,
        instance_number=2,
    )
    write_test_dicom(
        tmp_path / "valid.dcm",
        np.full((3, 3), 9, dtype=np.int16),
        series_uid=valid_uid,
        instance_number=1,
    )
    dataset = pydicom.dcmread(str(invalid_path))
    del dataset.ImagePositionPatient
    save_test_dataset(dataset, invalid_path)

    serieses, stats = read_dicom_serieses_with_stats(tmp_path)

    assert len(serieses) == 1
    assert serieses[0].series_uid == valid_uid
    assert stats.valid_original_ct_images == 1
    assert stats.invalid_series_count == 1
    assert stats.skipped_invalid_series_files == 2
    assert stats.invalid_series_reasons == {"incomplete slice geometry": 1}


def test_reader_returns_scan_skip_counts(tmp_path):
    valid_uid = generate_uid()
    write_test_dicom(
        tmp_path / "valid1.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=valid_uid,
        instance_number=1,
    )
    write_test_dicom(
        tmp_path / "valid2.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=valid_uid,
        instance_number=2,
    )
    write_test_dicom(
        tmp_path / "mr.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        modality="MR",
    )
    write_test_dicom(
        tmp_path / "derived_ct.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        image_type=["DERIVED", "SECONDARY"],
    )
    missing_metadata_path = write_test_dicom(
        tmp_path / "missing_metadata.dcm",
        np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
    )
    missing_metadata = pydicom.dcmread(str(missing_metadata_path))
    del missing_metadata.SeriesInstanceUID
    save_test_dataset(missing_metadata, missing_metadata_path)
    (tmp_path / "not_dicom.txt").write_text("not a dicom file", encoding="utf-8")

    serieses, stats = read_dicom_serieses_with_stats(tmp_path)

    assert len(serieses) == 1
    assert stats.files_seen == 6
    assert stats.dicom_files_read == 5
    assert stats.valid_original_ct_images == 2
    assert stats.skipped_unreadable == 1
    assert stats.skipped_non_ct == 1
    assert stats.skipped_non_original == 1
    assert stats.skipped_missing_metadata == 1
    assert stats.skipped_invalid_series_files == 0
    assert stats.skipped_files == 4
