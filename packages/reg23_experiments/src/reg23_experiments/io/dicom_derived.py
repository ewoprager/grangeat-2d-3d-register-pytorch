"""
Saving a modified copy of DICOM images (a CT series, or a single image such as an X-ray), where each output image
inherits all the metadata of its source image.

Only the pixel values, the identifiers of the new instances/series, and the elements DICOM uses to mark an image as
derived are changed:

- `SOPInstanceUID` (and the file meta `MediaStorageSOPInstanceUID`): new for every slice (unless
  `keep_sop_instance_uids` is set, in which case each image keeps its source's UID).
- `SeriesInstanceUID`: new, shared by all slices of the output series (unless `keep_series_uid` is set, in which case
  the source series' UID is kept).
- `ImageType` value 1: set to "DERIVED".
- `DerivationDescription`: set to the given description.
- `SourceImageSequence`: a reference to the source slice is appended (any existing items are kept), unless the SOP
  Instance UIDs are kept, as the image would then reference itself.
- `SmallestImagePixelValue`, `LargestImagePixelValue`, `SmallestPixelValueInSeries`, `LargestPixelValueInSeries`:
  updated, if present.

`StudyInstanceUID` and `FrameOfReferenceUID` are kept, so the output belongs to the same study and shares the spatial
coordinate system of the source.

New UIDs are derived deterministically from the source UIDs and a caller-provided string (which should describe the
processing and its parameters), so re-running identical processing produces identical UIDs.
"""

import logging
import pathlib
from collections.abc import Sequence

import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.uid import generate_uid

from reg23_experiments.data.structs import Error

__all__ = ["save_derived_dicom_images", "save_derived_ct_series"]

logger = logging.getLogger(__name__)


def _derived_uid(source_uid: str, uid_entropy: str) -> str:
    return generate_uid(entropy_srcs=[str(source_uid), uid_entropy])


def _read_pixels(dataset: pydicom.FileDataset, path: pathlib.Path) -> np.ndarray | Error:
    if dataset.file_meta.TransferSyntaxUID.is_compressed:
        try:
            dataset.decompress()
        except Exception as e:
            return Error(f"Failed to decompress pixel data of DICOM file '{str(path)}': {e}")
        logger.info(f"Pixel data of '{str(path)}' was compressed; it will be saved uncompressed.")
    if not dataset.file_meta.TransferSyntaxUID.is_little_endian:
        return Error(f"DICOM file '{str(path)}' uses a big-endian transfer syntax, which is not supported.")
    if int(dataset.get("SamplesPerPixel", 1)) != 1 or int(dataset.get("NumberOfFrames", 1)) != 1:
        return Error(f"DICOM file '{str(path)}' is not a single-frame, single-sample image.")
    return dataset.pixel_array.copy()


def _stored_value_range(dataset: Dataset) -> tuple[int, int]:
    bits_stored = int(dataset.BitsStored)
    if int(dataset.PixelRepresentation) == 1:
        return -(1 << (bits_stored - 1)), (1 << (bits_stored - 1)) - 1
    return 0, (1 << bits_stored) - 1


def save_derived_dicom_images(  #
        *,  #
        source_paths: Sequence[pathlib.Path],  #
        output_paths: Sequence[pathlib.Path],  #
        values: np.ndarray,  #
        changed: np.ndarray | None,  #
        derivation_description: str,  #
        uid_entropy: str,  #
        keep_series_uid: bool = False,  #
        keep_sop_instance_uids: bool = False,  #
) -> list[pathlib.Path] | Error:
    """
    Save modified copies of single-frame DICOM images that belong to one series (e.g. the slices of a CT, or a single
    X-ray). Output image `k` is a copy of the file `source_paths[k]` with the pixel values taken from `values[k]`, saved
    to `output_paths[k]`.

    :param source_paths: the source image files, in the order of the first axis of `values`.
    :param output_paths: where to save each output image; none may already exist.
    :param values: (images, rows, columns) array of the new values after the rescale slope and intercept are applied
    (i.e. in HU for CT).
    :param changed: optional bool array of the same shape as `values`; if given, only these pixels are written, and
    all other stored values are kept exactly as they are in the source files.
    :param derivation_description: free text stored in `DerivationDescription`; truncated to 1024 characters.
    :param uid_entropy: string combined with the source UIDs to generate the new UIDs.
    :param keep_series_uid: if True, the outputs keep the source series' `SeriesInstanceUID` (or lack of one) instead
    of being given a new one. The SOP Instance UIDs are still new. Note that the output then claims to be the same
    series as the source, so tools that group images by series UID may mix the two if they see both.
    :param keep_sop_instance_uids: if True, each output image keeps its source image's `SOPInstanceUID` instead of
    being given a new one, and no `SourceImageSequence` reference is added. The output is then indistinguishable by UID
    from its source, so a PACS or other tool that sees both will treat them as the same instance.
    :return: the paths of the saved files, or an Error.
    """
    output_paths = [pathlib.Path(p) for p in output_paths]
    if values.ndim != 3 or values.shape[0] != len(source_paths):
        return Error(f"Values of shape {values.shape} do not match {len(source_paths)} source images.")
    if len(output_paths) != len(source_paths):
        return Error(f"{len(output_paths)} output paths given for {len(source_paths)} source images.")
    if changed is not None and changed.shape != values.shape:
        return Error(f"Mask of shape {changed.shape} does not match values of shape {values.shape}.")
    if len(set(p.resolve() for p in output_paths)) != len(output_paths):
        return Error("Output paths are not unique.")
    if existing := [p for p in output_paths if p.exists()]:
        return Error(f"{len(existing)} output file(s) already exist, e.g. '{str(existing[0])}'.")

    # First pass: compute the new stored values for every slice (needed up front for the series-wide min/max)
    new_slices: list[np.ndarray] = []
    series_uids: set[str] = set()
    clipped_count = 0
    for k, path in enumerate(source_paths):
        path = pathlib.Path(path)
        try:
            dataset = pydicom.dcmread(path)
        except Exception as e:
            return Error(f"Failed to read DICOM file '{str(path)}': {e}")
        stored = _read_pixels(dataset, path)
        if isinstance(stored, Error):
            return stored
        if stored.shape != values.shape[1:]:
            return Error(f"Slice '{str(path)}' has shape {stored.shape}; expected {values.shape[1:]}.")
        slope = float(dataset.get("RescaleSlope", 1.0))
        intercept = float(dataset.get("RescaleIntercept", 0.0))
        low, high = _stored_value_range(dataset)
        selection = np.ones(stored.shape, dtype=bool) if changed is None else changed[k]
        if selection.any():
            new_values = np.rint((values[k][selection].astype(np.float64) - intercept) / slope)
            clipped_count += int(np.count_nonzero((new_values < low) | (new_values > high)))
            stored[selection] = np.clip(new_values, low, high).astype(stored.dtype)
        new_slices.append(stored)
        # A series without a UID is identified by its directory
        series_uids.add(str(dataset.get("SeriesInstanceUID", "")) or str(path.parent.resolve()))
    if clipped_count:
        logger.warning(f"{clipped_count} voxel value(s) were outside the representable range and were clipped.")
    if len(series_uids) != 1:
        return Error(f"Source slices belong to {len(series_uids)} different series; expected exactly 1.")
    new_series_uid = None if keep_series_uid else _derived_uid(next(iter(series_uids)), uid_entropy)
    series_min = int(min(s.min() for s in new_slices))
    series_max = int(max(s.max() for s in new_slices))

    # Second pass: write each image, inheriting all of its source image's metadata
    for parent in {p.parent for p in output_paths}:
        parent.mkdir(parents=True, exist_ok=True)
    for k, (path, output_path) in enumerate(zip(source_paths, output_paths)):
        dataset = pydicom.dcmread(path)
        if dataset.file_meta.TransferSyntaxUID.is_compressed:
            dataset.decompress()
        stored = new_slices[k]
        dataset.PixelData = stored.astype(stored.dtype.newbyteorder("<"), copy=False).tobytes()

        had_sop_uid = "SOPInstanceUID" in dataset
        source_sop_uid = str(dataset.get("SOPInstanceUID", "")) or str(pathlib.Path(path).resolve())
        if not (keep_sop_instance_uids and had_sop_uid):
            new_sop_uid = _derived_uid(source_sop_uid, uid_entropy)
            dataset.SOPInstanceUID = new_sop_uid
            dataset.file_meta.MediaStorageSOPInstanceUID = new_sop_uid
        if new_series_uid is not None:
            dataset.SeriesInstanceUID = new_series_uid

        if "ImageType" in dataset:
            image_type = list(dataset.ImageType) if dataset["ImageType"].VM > 1 else [str(dataset.ImageType)]
            image_type[0] = "DERIVED"
            dataset.ImageType = image_type
        else:
            dataset.ImageType = ["DERIVED", "SECONDARY"]
        dataset.DerivationDescription = derivation_description[:1024]
        if had_sop_uid and not keep_sop_instance_uids and "SOPClassUID" in dataset:
            source_reference = Dataset()
            source_reference.ReferencedSOPClassUID = dataset.SOPClassUID
            source_reference.ReferencedSOPInstanceUID = source_sop_uid
            if "SourceImageSequence" in dataset:  # keep the source's own provenance, and add the source itself
                dataset.SourceImageSequence.append(source_reference)
            else:
                dataset.SourceImageSequence = DicomSequence([source_reference])

        for keyword, value in (("SmallestImagePixelValue", int(stored.min())),
                               ("LargestImagePixelValue", int(stored.max())),
                               ("SmallestPixelValueInSeries", series_min),
                               ("LargestPixelValueInSeries", series_max)):
            if keyword in dataset:
                setattr(dataset, keyword, value)

        try:
            dataset.save_as(output_path)
        except Exception as e:
            return Error(f"Failed to save DICOM file '{str(output_path)}': {e}")
    series_description = f"series '{new_series_uid}'" if new_series_uid is not None else (
        f"series (keeping source series UID '{next(iter(series_uids))}')")
    logger.info(f"Saved {len(output_paths)} image(s) of derived {series_description} to "
                f"'{str(output_paths[0].parent)}'.")
    return output_paths


def save_derived_ct_series(  #
        *,  #
        source_paths: Sequence[pathlib.Path],  #
        volume_hu: np.ndarray,  #
        changed: np.ndarray | None,  #
        output_dir: pathlib.Path,  #
        derivation_description: str,  #
        uid_entropy: str,  #
        keep_series_uid: bool = False,  #
) -> list[pathlib.Path] | Error:
    """
    Save a modified copy of a DICOM CT series. Output slice `k` is a copy of the file `source_paths[k]` with the pixel
    values taken from `volume_hu[k]`, and is saved under the same file name in `output_dir`. See
    `save_derived_dicom_images` for the parameters.
    """
    output_paths = [output_dir / pathlib.Path(p).name for p in source_paths]
    if len(set(output_paths)) != len(output_paths):
        return Error("Source slice files do not have unique file names.")
    return save_derived_dicom_images(source_paths=source_paths, output_paths=output_paths, values=volume_hu,
                                     changed=changed, derivation_description=derivation_description,
                                     uid_entropy=uid_entropy, keep_series_uid=keep_series_uid)
