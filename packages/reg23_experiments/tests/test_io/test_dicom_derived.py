import pathlib

import numpy as np
import pydicom
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from reg23_experiments.data.structs import Error
from reg23_experiments.io.dicom_derived import save_derived_ct_series, save_derived_dicom_images


def _write_synthetic_series(directory: pathlib.Path, stored: np.ndarray) -> list[pathlib.Path]:
    directory.mkdir(parents=True, exist_ok=True)
    study_uid, series_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
    paths = []
    for k, slice_stored in enumerate(stored):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        sop_uid = generate_uid()
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        path = directory / f"slice_{k:04d}.dcm"
        ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.Modality = "CT"
        ds.PatientName = "Phantom^Head"
        ds.SeriesDescription = "Synthetic"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.InstanceNumber = k + 1
        ds.ImagePositionPatient = [0.0, 0.0, 0.7 * k]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.PixelSpacing = [0.5, 0.5]
        ds.SliceThickness = 1.0
        ds.Rows, ds.Columns = slice_stored.shape
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 12
        ds.HighBit = 11
        ds.PixelRepresentation = 0
        ds.RescaleIntercept = -1024
        ds.RescaleSlope = 1
        ds.LargestImagePixelValue = int(slice_stored.max())
        ds.PixelData = slice_stored.astype("<u2").tobytes()
        ds.save_as(path, enforce_file_format=True)
        paths.append(path)
    return paths


def test_save_derived_ct_series(tmp_path: pathlib.Path) -> None:
    rng = np.random.default_rng(0)
    stored = rng.integers(0, 4096, size=(4, 8, 10), dtype=np.uint16)
    source_paths = _write_synthetic_series(tmp_path / "source", stored)
    volume_hu = stored.astype(np.float32) - 1024.0

    changed = np.zeros(stored.shape, dtype=bool)
    changed[1, 2:5, 3:7] = True
    volume_hu[changed] = 40.0  # -> stored value 1064
    volume_hu[0, 0, 0] = 1.0e6  # not in `changed`, so must be ignored
    volume_hu[1, 2, 3] = 1.0e6  # in `changed`; must be clipped to 4095

    output_dir = tmp_path / "output"
    result = save_derived_ct_series(source_paths=source_paths, volume_hu=volume_hu, changed=changed,
                                    output_dir=output_dir, derivation_description="test derivation",
                                    uid_entropy="test")
    assert not isinstance(result, Error), result
    assert [p.name for p in result] == [p.name for p in source_paths]

    new_series_uids = set()
    for k, (source_path, output_path) in enumerate(zip(source_paths, result)):
        source = pydicom.dcmread(source_path)
        output = pydicom.dcmread(output_path)

        # Pixel values: only the changed voxels differ
        expected = stored[k].copy()
        expected[changed[k]] = 1064
        if k == 1:
            expected[2, 3] = 4095
        assert np.array_equal(output.pixel_array, expected)

        # UIDs
        assert output.SOPInstanceUID != source.SOPInstanceUID
        assert output.file_meta.MediaStorageSOPInstanceUID == output.SOPInstanceUID
        assert output.SeriesInstanceUID != source.SeriesInstanceUID
        assert output.StudyInstanceUID == source.StudyInstanceUID
        assert output.FrameOfReferenceUID == source.FrameOfReferenceUID
        new_series_uids.add(output.SeriesInstanceUID)

        # Derivation markers
        assert list(output.ImageType) == ["DERIVED", "PRIMARY", "AXIAL"]
        assert output.DerivationDescription == "test derivation"
        assert output.SourceImageSequence[-1].ReferencedSOPInstanceUID == source.SOPInstanceUID
        assert output.LargestImagePixelValue == int(expected.max())

        # All other metadata inherited unchanged
        modified = {"SOPInstanceUID", "SeriesInstanceUID", "ImageType", "DerivationDescription", "SourceImageSequence",
                    "LargestImagePixelValue", "PixelData"}
        for element in source:
            if element.keyword not in modified:
                assert output[element.tag].value == element.value, element.keyword
    assert len(new_series_uids) == 1

    # Deterministic: identical processing gives identical UIDs; existing outputs are not overwritten
    again = save_derived_ct_series(source_paths=source_paths, volume_hu=volume_hu, changed=changed,
                                   output_dir=tmp_path / "again", derivation_description="test derivation",
                                   uid_entropy="test")
    assert not isinstance(again, Error)
    assert pydicom.dcmread(again[0]).SOPInstanceUID == pydicom.dcmread(result[0]).SOPInstanceUID
    assert isinstance(save_derived_ct_series(source_paths=source_paths, volume_hu=volume_hu, changed=changed,
                                             output_dir=output_dir, derivation_description="x", uid_entropy="test"),
                      Error)


def test_save_derived_ct_series_keep_series_uid(tmp_path: pathlib.Path) -> None:
    stored = np.random.default_rng(1).integers(0, 4096, size=(3, 6, 5), dtype=np.uint16)
    source_paths = _write_synthetic_series(tmp_path / "source", stored)
    volume_hu = stored.astype(np.float32) - 1024.0
    changed = np.zeros(stored.shape, dtype=bool)
    changed[0, 1:3, 1:3] = True
    volume_hu[changed] = 40.0

    result = save_derived_ct_series(source_paths=source_paths, volume_hu=volume_hu, changed=changed,
                                    output_dir=tmp_path / "output", derivation_description="test derivation",
                                    uid_entropy="test", keep_series_uid=True)
    assert not isinstance(result, Error), result
    for source_path, output_path in zip(source_paths, result):
        source = pydicom.dcmread(source_path)
        output = pydicom.dcmread(output_path)
        assert output.SeriesInstanceUID == source.SeriesInstanceUID
        assert output.SOPInstanceUID != source.SOPInstanceUID
        assert output.file_meta.MediaStorageSOPInstanceUID == output.SOPInstanceUID


def test_save_derived_dicom_images_to_given_path(tmp_path: pathlib.Path) -> None:
    stored = np.random.default_rng(2).integers(0, 4096, size=(1, 7, 9), dtype=np.uint16)
    source_paths = _write_synthetic_series(tmp_path / "source", stored)
    values = stored.astype(np.float32) - 1024.0
    changed = np.zeros(stored.shape, dtype=bool)
    changed[0, 3, 4] = True
    values[changed] = 0.0  # -> stored value 1024

    output_path = tmp_path / "elsewhere" / "image_without_extension"
    result = save_derived_dicom_images(source_paths=source_paths, output_paths=[output_path], values=values,
                                       changed=changed, derivation_description="test derivation", uid_entropy="test",
                                       keep_series_uid=True)
    assert not isinstance(result, Error), result
    assert result == [output_path]
    source = pydicom.dcmread(source_paths[0])
    output = pydicom.dcmread(output_path)
    expected = stored[0].copy()
    expected[3, 4] = 1024
    assert np.array_equal(output.pixel_array, expected)
    assert output.SeriesInstanceUID == source.SeriesInstanceUID
    assert output.SOPInstanceUID != source.SOPInstanceUID
    # an existing output is not overwritten
    assert isinstance(save_derived_dicom_images(source_paths=source_paths, output_paths=[output_path], values=values,
                                                changed=changed, derivation_description="x", uid_entropy="test"),
                      Error)


def test_save_derived_dicom_images_keep_sop_instance_uids(tmp_path: pathlib.Path) -> None:
    stored = np.random.default_rng(3).integers(0, 4096, size=(2, 6, 5), dtype=np.uint16)
    source_paths = _write_synthetic_series(tmp_path / "source", stored)
    values = stored.astype(np.float32) - 1024.0
    output_paths = [tmp_path / "output" / f"{k}.dcm" for k in range(len(source_paths))]
    result = save_derived_dicom_images(source_paths=source_paths, output_paths=output_paths, values=values,
                                       changed=None, derivation_description="test derivation", uid_entropy="test",
                                       keep_series_uid=True, keep_sop_instance_uids=True)
    assert not isinstance(result, Error), result
    for source_path, output_path in zip(source_paths, result):
        source = pydicom.dcmread(source_path)
        output = pydicom.dcmread(output_path)
        assert output.SeriesInstanceUID == source.SeriesInstanceUID
        assert output.SOPInstanceUID == source.SOPInstanceUID
        assert output.file_meta.MediaStorageSOPInstanceUID == source.SOPInstanceUID
        assert output.ImageType[0] == "DERIVED"
        assert "SourceImageSequence" not in output
