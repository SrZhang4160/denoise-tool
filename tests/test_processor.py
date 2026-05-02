import numpy as np
import pydicom
from pydicom.uid import generate_uid

from subtle_filter.config import FilterConfig
from subtle_filter.pipeline import process_dicom_series

from tests.dicom_factory import write_test_dicom


def test_processor_runs_shared_pipeline(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    for index in range(3):
        write_test_dicom(
            source_dir / f"slice{index}.dcm",
            np.full((4, 4), index, dtype=np.int16),
            series_uid=series_uid,
            instance_number=index,
        )

    result = process_dicom_series(
        source_dir,
        dest_dir,
        FilterConfig(window_shape=(1, 1, 0), keep_fraction=0.5, backend="numpy"),
    )

    assert result.slices_processed == 3
    assert len(result.files_written) == 3
    assert result.series_processed == 1
    assert result.stats.valid_original_ct_images == 3


def test_processor_writes_all_valid_ct_series(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    study_uid = generate_uid()
    first_uid = generate_uid()
    second_uid = generate_uid()
    write_test_dicom(
        source_dir / "series1_slice1.dcm",
        np.ones((3, 3), dtype=np.int16),
        study_uid=study_uid,
        series_uid=first_uid,
        series_number=1,
        instance_number=1,
    )
    write_test_dicom(
        source_dir / "series2_slice1.dcm",
        np.full((3, 3), 2, dtype=np.int16),
        study_uid=study_uid,
        series_uid=second_uid,
        series_number=2,
        instance_number=1,
    )

    result = process_dicom_series(
        source_dir,
        dest_dir,
        FilterConfig(window_shape=(0, 0, 0), keep_fraction=1.0, backend="numpy"),
    )

    outputs = [pydicom.dcmread(str(path), stop_before_pixels=True) for path in result.files_written]
    assert result.slices_processed == 2
    assert len(result.files_written) == 2
    assert result.series_processed == 2
    assert result.stats.valid_original_ct_images == 2
    assert len({dataset.SeriesInstanceUID for dataset in outputs}) == 2
    assert {int(dataset.SeriesNumber) for dataset in outputs} == {3, 4}


def test_processor_skips_series_that_are_too_small_for_filter_window(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    study_uid = generate_uid()
    topogram_uid = generate_uid()
    diagnostic_uid = generate_uid()
    write_test_dicom(
        source_dir / "topogram.dcm",
        np.ones((3, 3), dtype=np.int16),
        study_uid=study_uid,
        series_uid=topogram_uid,
        series_number=1,
        series_description="TOPOGRAM",
        instance_number=1,
    )
    for index in range(3):
        write_test_dicom(
            source_dir / f"diagnostic_{index}.dcm",
            np.full((3, 3), index, dtype=np.int16),
            study_uid=study_uid,
            series_uid=diagnostic_uid,
            series_number=2,
            series_description="CHEST",
            instance_number=index + 1,
        )

    result = process_dicom_series(
        source_dir,
        dest_dir,
        FilterConfig(window_shape=(1, 1, 0), keep_fraction=0.5, backend="numpy"),
    )

    assert result.slices_processed == 3
    assert len(result.files_written) == 3
    assert result.series_processed == 1
    assert result.stats.valid_original_ct_images == 4
    assert result.stats.skipped_invalid_series_files == 1
    assert result.stats.invalid_series_count == 1
    assert result.stats.invalid_series_reasons == {
        "filter window larger than series shape": 1
    }
