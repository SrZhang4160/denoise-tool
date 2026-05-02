import numpy as np
from pydicom.uid import generate_uid

from subtle_filter.imaging_io.dicom_reader import read_dicom_series

from tests.dicom_factory import write_test_dicom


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
