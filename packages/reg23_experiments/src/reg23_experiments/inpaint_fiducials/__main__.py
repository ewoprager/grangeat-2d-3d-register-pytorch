import argparse
import logging
import pathlib
import pprint

import numpy as np
import SimpleITK as sitk

from reg23_experiments.data.structs import Error
from reg23_experiments.io.command_line import get_string_required
from reg23_experiments.io.dicom_derived import save_derived_ct_series
from reg23_experiments.io.serialize import serialize_recursive
from reg23_experiments.io.sitk import DCMSeriesInfo, find_ct_series, load_ct_series, load_image_file
from reg23_experiments.ops.inpaint import InpaintParameters, InpaintResult, remove_fiducials
from reg23_experiments.utils import logs_setup

logger = logging.getLogger(__name__)

_OUTPUT_SUFFIX = "_fiducials_removed"


def acquire_ct_series_uid(ct_path: pathlib.Path, series_uid: str | None) -> str | Error:
    series: dict[str, DCMSeriesInfo] | Error = find_ct_series(ct_path)
    if isinstance(series, Error):
        return series
    if not series:
        return Error(f"No DICOM CT series found at path '{str(ct_path)}'.")
    if series_uid is not None:
        if series_uid not in series:
            return Error(f"Series '{series_uid}' not found at path '{str(ct_path)}'; found: {list(series)}.")
        return series_uid
    if len(series) == 1:
        return next(iter(series))
    return get_string_required(  #
        "Please choose one of the following CT series:\n" + "\n".join(
            f"{k}:\n\t{pprint.pformat(serialize_recursive(v))}\n" for k, v in series.items()),  #
        lambda k: None if k in series else Error(f"String '{k}' does not name a series.")  #
    )


def default_output_path(ct_path: pathlib.Path) -> pathlib.Path:
    if ct_path.is_dir():
        return ct_path.parent / f"{ct_path.name}{_OUTPUT_SUFFIX}"
    name = ct_path.name
    for suffix in (".nii.gz", ct_path.suffix):
        if suffix and name.endswith(suffix):
            return ct_path.with_name(f"{name[:-len(suffix)]}{_OUTPUT_SUFFIX}{suffix}")
    return ct_path.with_name(f"{name}{_OUTPUT_SUFFIX}")


def inpaint_image(image: sitk.Image, *, params: InpaintParameters,
                  extrusion_axis: np.ndarray | None) -> tuple[np.ndarray, InpaintResult] | Error:
    """
    :return: (the image's voxel array, indexed (z, y, x), in HU; the inpainting result)
    """
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        return Error(f"Expected a 3D scalar image; got dimension {image.GetDimension()} with "
                     f"{image.GetNumberOfComponentsPerPixel()} component(s) per pixel.")
    volume = sitk.GetArrayFromImage(image)
    spacing = np.array(image.GetSpacing()[::-1], dtype=np.float64)  # sitk is (x, y, z); the array is (z, y, x)
    logger.info(f"Loaded volume of size (z, y, x) = {volume.shape} with spacing {spacing.tolist()} mm; value range "
                f"[{volume.min()}, {volume.max()}].")
    result = remove_fiducials(volume, spacing, params=params, extrusion_axis=extrusion_axis)
    if not result.markers:
        return Error(f"No fiducial markers found above {params.marker_threshold_hu} HU with a volume of at least "
                     f"{params.min_marker_volume} mm^3; nothing to do.")
    return volume, result


def save_mask(result: InpaintResult, reference: sitk.Image, mask_path: pathlib.Path) -> None:
    mask_image = sitk.GetImageFromArray(result.mask.astype(np.uint8))
    mask_image.CopyInformation(reference)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(mask_image, str(mask_path), useCompression=True)
    logger.info(f"Saved mask of replaced voxels to '{str(mask_path)}'.")


def describe(result: InpaintResult, params: InpaintParameters) -> tuple[str, str]:
    """
    :return: (a human-readable description of the derivation, a string that identifies the processing exactly, used
    to derive the new SOP Instance UIDs)
    """
    description = (f"Fiducial markers removed by inpainting (reg23_experiments.inpaint_fiducials): "
                   f"{len(result.markers)} marker(s) above {params.marker_threshold_hu:g} HU replaced within "
                   f"{params.mask_radius:g} mm of their centres.")
    uid_entropy = (f"reg23_experiments.inpaint_fiducials;{params};"
                   f"axis={np.round(result.extrusion_axis, 6).tolist()}")
    return description, uid_entropy


def main(  #
        *,  #
        ct_path: str,  #
        output_path: str | None,  #
        series_uid: str | None,  #
        params: InpaintParameters,  #
        extrusion_axis: list[float] | None,  #
        mask_path: str | None,  #
) -> int:
    ct_path = pathlib.Path(ct_path)
    if ct_path.is_file() and ct_path.suffix.lower() == ".dcm":
        ct_path = ct_path.parent  # a single slice of a DICOM series was given
    if not ct_path.exists():
        logger.error(f"Path '{str(ct_path)}' does not exist.")
        return 1
    output = pathlib.Path(output_path) if output_path is not None else default_output_path(ct_path)
    if output.resolve() == ct_path.resolve():
        logger.error("The output path must differ from the input path.")
        return 1
    if output.exists() and (output.is_file() or any(output.iterdir())):
        logger.error(f"Output path '{str(output)}' already exists and is not empty; choose another with "
                     f"--output-path, or remove it.")
        return 1
    axis = None if extrusion_axis is None else np.array(extrusion_axis, dtype=np.float64)

    if ct_path.is_dir():
        # --- DICOM series ---
        uid = acquire_ct_series_uid(ct_path, series_uid)
        if isinstance(uid, Error):
            logger.error(f"Failed to choose a CT series: {uid.description}")
            return 1
        # `load_ct_series` loads exactly these files, in this order, so slice k of the volume comes from file k
        source_paths = [pathlib.Path(p) for p in sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(ct_path), uid)]
        image = load_ct_series(ct_path, uid)
        if isinstance(image, Error):
            logger.error(f"Failed to load CT series: {image.description}")
            return 1
        inpainted = inpaint_image(image, params=params, extrusion_axis=axis)
        if isinstance(inpainted, Error):
            logger.error(inpainted.description)
            return 1
        volume, result = inpainted
        if volume.shape[0] != len(source_paths):
            logger.error(f"Loaded {volume.shape[0]} slices, but the series has {len(source_paths)} files.")
            return 1
        description, uid_entropy = describe(result, params)
        saved = save_derived_ct_series(source_paths=source_paths, volume_hu=result.volume, changed=result.mask,
                                       output_dir=output, derivation_description=description, uid_entropy=uid_entropy,
                                       keep_series_uid=True)
        if isinstance(saved, Error):
            logger.error(f"Failed to save the new CT series: {saved.description}")
            return 1
    else:
        # --- single image file (e.g. NIfTI, NRRD, MetaImage) ---
        image = load_image_file(ct_path)
        if isinstance(image, Error):
            logger.error(f"Failed to load CT: {image.description}")
            return 1
        inpainted = inpaint_image(image, params=params, extrusion_axis=axis)
        if isinstance(inpainted, Error):
            logger.error(inpainted.description)
            return 1
        volume, result = inpainted
        new_volume = volume.copy()
        new_values = result.volume[result.mask]
        if np.issubdtype(new_volume.dtype, np.integer):
            limits = np.iinfo(new_volume.dtype)
            new_values = np.clip(np.rint(new_values), limits.min, limits.max)
        new_volume[result.mask] = new_values.astype(new_volume.dtype)
        new_image = sitk.GetImageFromArray(new_volume)
        new_image.CopyInformation(image)
        for key in image.GetMetaDataKeys():
            new_image.SetMetaData(key, image.GetMetaData(key))
        output.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(new_image, str(output))
        logger.info(f"Saved inpainted CT to '{str(output)}'. (Image files carry no DICOM UIDs to update.)")

    if mask_path is not None:
        save_mask(result, image, pathlib.Path(mask_path))
    logger.info(f"Done: {len(result.markers)} marker(s) removed; {int(result.mask.sum())} voxels replaced. Output: "
                f"'{str(output)}'.")
    return 0


if __name__ == "__main__":
    _defaults = InpaintParameters()

    parser = argparse.ArgumentParser(  #
        description="Remove spherical, high-attenuation fiducial markers (e.g. steel ball bearings) from a CT by "
                    "inpainting, and save the result as a new CT. For a DICOM series, each output slice inherits all "
                    "the metadata of its source slice, including its Series Instance UID, with new SOP Instance "
                    "UIDs.")
    parser.add_argument("-c", "--ct-path", type=str, required=True,  #
        help="A directory containing the CT's DICOM files (or one of its .dcm files), or a single image file (e.g. "
             ".nii.gz, .nrrd, .mha).")
    parser.add_argument("-o", "--output-path", type=str, default=None,  #
        help=f"Where to save the result: a directory for DICOM input, or a file for image-file input. Must not "
             f"already exist (or be empty). Default: next to the input, with '{_OUTPUT_SUFFIX}' appended to its name.")
    parser.add_argument("-s", "--series-uid", type=str, default=None,  #
        help="The SeriesInstanceUID to process if the directory contains several series; if not given and there are "
             "several, you will be asked to choose.")
    parser.add_argument("-r", "--mask-radius", type=float, default=_defaults.mask_radius,  #
        help=f"Radius in mm, around each marker centre, of the region that is replaced. Should cover the marker, its "
             f"blooming and any dark ring around it. Default = {_defaults.mask_radius}.")
    parser.add_argument("-t", "--marker-threshold", type=float, default=_defaults.marker_threshold_hu,  #
        help=f"Voxels above this value (HU) are taken to belong to markers. Default = "
             f"{_defaults.marker_threshold_hu}.")
    parser.add_argument("--min-marker-volume", type=float, default=_defaults.min_marker_volume,  #
        help=f"Connected regions above the marker threshold with a smaller volume (mm^3) are ignored. Default = "
             f"{_defaults.min_marker_volume}.")
    parser.add_argument("--extrusion-axis", type=float, nargs=3, default=None, metavar=("Z", "Y", "X"),  #
        help="Direction (in array order z, y, x) along which the phantom's 3D-printed infill walls are extruded; used "
             "to continue the infill through the inpainted regions. Default: estimated from the CT.")
    parser.add_argument("-m", "--mask-path", type=str, default=None,  #
        help="If given, also save a mask of the replaced voxels to this image file (e.g. mask.nrrd), for checking.")
    parser.add_argument("-l", "--log-level", type=str, default=None,  #
        help=f"Set the log level; options: [{', '.join(logging._nameToLevel.keys())}]; default = INFO.")

    args = parser.parse_args()

    logs_setup.setup_logger(level=args.log_level)

    exit(main(  #
        ct_path=args.ct_path,  #
        output_path=args.output_path,  #
        series_uid=args.series_uid,  #
        params=InpaintParameters(mask_radius=args.mask_radius, marker_threshold_hu=args.marker_threshold,
                                 min_marker_volume=args.min_marker_volume),  #
        extrusion_axis=args.extrusion_axis,  #
        mask_path=args.mask_path,  #
    ))
