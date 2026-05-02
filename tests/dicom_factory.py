import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

DEFAULT_STUDY_UID = generate_uid()


def write_test_dicom(
    path,
    pixel_array,
    *,
    series_uid,
    instance_number,
    study_uid=None,
    image_type=None,
    modality="CT",
    series_number=7,
    series_description="CHEST",
    pixel_spacing=(1.0, 1.0),
    image_orientation_patient=(1, 0, 0, 0, 1, 0),
    image_position_patient=None,
    sop_instance_uid=None,
    rescale_slope=1.0,
    rescale_intercept=0.0,
):
    image_type = image_type or ["ORIGINAL", "PRIMARY", "AXIAL"]
    study_uid = study_uid or DEFAULT_STUDY_UID
    sop_instance_uid = sop_instance_uid or generate_uid()
    if image_position_patient is None:
        image_position_patient = [0, 0, float(instance_number)]

    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = CTImageStorage
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.PatientName = "Test^Patient"
    dataset.PatientID = "TEST"
    dataset.StudyInstanceUID = study_uid
    dataset.SeriesInstanceUID = series_uid
    dataset.Modality = modality
    dataset.ImageType = image_type
    dataset.SeriesNumber = series_number
    dataset.SeriesDescription = series_description
    dataset.InstanceNumber = instance_number
    dataset.ImagePositionPatient = list(image_position_patient)
    dataset.ImageOrientationPatient = list(image_orientation_patient)
    dataset.PixelSpacing = list(pixel_spacing)
    dataset.Rows, dataset.Columns = pixel_array.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleSlope = rescale_slope
    dataset.RescaleIntercept = rescale_intercept
    dataset.RescaleType = "HU"
    dataset.PixelData = pixel_array.astype(np.int16).tobytes()
    save_test_dataset(dataset, path)
    return path


def save_test_dataset(dataset, path):
    try:
        dataset.save_as(str(path), enforce_file_format=True)
    except TypeError as exc:
        if "enforce_file_format" not in str(exc):
            raise
        dataset.save_as(str(path), write_like_original=False)
