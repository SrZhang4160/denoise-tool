import numpy as np
import pydicom
import pytest
import warnings
from pydicom.uid import generate_uid

from subtle_filter.interfaces.cli import run_filter

from tests.dicom_factory import save_test_dataset, write_test_dicom


def test_run_filter_cli_uses_default_config(tmp_path, monkeypatch, capsys):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    for index in range(3):
        write_test_dicom(
            source_dir / f"slice{index}.dcm",
            pixel_array=(index + 1) * np.ones((3, 3), dtype=np.int16),
            series_uid=series_uid,
            instance_number=index + 1,
        )

    monkeypatch.setattr(
        "sys.argv",
        ["run-filter", str(source_dir), str(dest_dir)],
    )

    run_filter()

    captured = capsys.readouterr()
    assert "processed 3 slices" in captured.out
    assert len(list(dest_dir.glob("*.dcm"))) == 3


def test_run_filter_cli_logs_simple_summary(tmp_path, monkeypatch, capsys, caplog):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    for index in range(3):
        write_test_dicom(
            source_dir / f"slice{index}.dcm",
            pixel_array=(index + 1) * np.ones((3, 3), dtype=np.int16),
            series_uid=series_uid,
            instance_number=index + 1,
        )
    write_test_dicom(
        source_dir / "mr.dcm",
        pixel_array=np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        modality="MR",
    )
    write_test_dicom(
        source_dir / "derived.dcm",
        pixel_array=np.ones((3, 3), dtype=np.int16),
        series_uid=generate_uid(),
        instance_number=1,
        image_type=["DERIVED", "SECONDARY"],
    )
    (source_dir / "not_dicom.txt").write_text("not dicom", encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        ["run-filter", str(source_dir), str(dest_dir)],
    )
    caplog.set_level("INFO", logger="subtle_filter.interfaces.cli")

    run_filter()

    captured = capsys.readouterr()
    assert "processed 3 slices" in captured.out
    assert f"wrote 3 DICOM files to {dest_dir}" in captured.out
    assert f"Scanning input directory: {source_dir}" in caplog.text
    assert "Found 3 valid ORIGINAL CT DICOM slices across 1 series" in caplog.text
    assert "Skipped 3 files: 1 non-DICOM/unreadable, 1 non-CT" in caplog.text
    assert "1 non-original/non-primary, 0 missing metadata, 0 invalid series" in caplog.text
    assert f"Wrote 3 DICOM files to {dest_dir}" in caplog.text
    assert "Completed in " in caplog.text


def test_run_filter_cli_reports_missing_config_without_traceback(tmp_path, monkeypatch, capsys):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    monkeypatch.setattr(
        "sys.argv",
        ["run-filter", "--config", str(tmp_path / "missing.yaml"), str(source_dir), str(dest_dir)],
    )

    with pytest.raises(SystemExit) as exc_info:
        run_filter()

    captured = capsys.readouterr()
    assert exc_info.value.code == 2
    assert "config file does not exist" in captured.err
    assert "Traceback" not in captured.err


def test_run_filter_cli_suppresses_nonfatal_pydicom_value_length_warnings(
    tmp_path, monkeypatch, capsys
):
    source_dir = tmp_path / "source"
    dest_dir = tmp_path / "dest"
    source_dir.mkdir()
    series_uid = generate_uid()
    for index in range(3):
        path = source_dir / f"slice{index}.dcm"
        write_test_dicom(
            path,
            pixel_array=(index + 1) * np.ones((3, 3), dtype=np.int16),
            series_uid=series_uid,
            instance_number=index + 1,
        )
        dataset = pydicom.dcmread(str(path))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            dataset.AccessionNumber = "varian_patients_0002_009"
            save_test_dataset(dataset, path)
    monkeypatch.setattr(
        "sys.argv",
        ["run-filter", str(source_dir), str(dest_dir)],
    )

    run_filter()

    captured = capsys.readouterr()
    assert "processed 3 slices" in captured.out
    assert "value length" not in captured.err
