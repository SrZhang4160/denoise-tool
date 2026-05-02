import numpy as np
import pydicom
from pydicom.uid import generate_uid

from subtle_filter.imaging_io.dicom_reader import read_dicom_series
from subtle_filter.imaging_io.dicom_writer import write_derived_series

from tests.dicom_factory import write_test_dicom


def test_writer_creates_derived_series_metadata(tmp_path):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    write_test_dicom(source_dir / "slice1.dcm", np.ones((3, 3)), series_uid=series_uid, instance_number=1)
    source = read_dicom_series(source_dir)

    written = write_derived_series(source, source.volume + 1, dest_dir, "DNE-ALRM denoised")

    assert len(written) == 1
    output = pydicom.dcmread(str(written[0]))
    assert output.SeriesInstanceUID != series_uid
    assert output.ImageType[0] == "DERIVED"
    assert "denoised" in output.SeriesDescription
    assert output.pixel_array[0, 0] == 2
