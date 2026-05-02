import numpy as np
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
