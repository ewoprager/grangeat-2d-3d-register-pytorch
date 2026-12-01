import argparse
import dataclasses
import logging
import pathlib
import pprint

import numpy as np
import pydicom
import SimpleITK as sitk

from reg23_experiments.data.structs import Error
from reg23_experiments.io.command_line import get_string_required
from reg23_experiments.io.dicom_derived import save_derived_ct_series, save_derived_dicom_images
from reg23_experiments.io.serialize import serialize_recursive
from reg23_experiments.io.sitk import DCMSeriesInfo, find_ct_series, load_ct_series, load_image_file
from reg23_experiments.ops.inpaint import InpaintParameters, InpaintResult, remove_fiducials
from reg23_experiments.ops.inpaint_xray import XrayInpaintParameters, XrayInpaintResult, remove_fiducials_2d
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


def check_output_path(input_path: pathlib.Path, output_path: str | None) -> pathlib.Path | Error:
    output = pathlib.Path(output_path) if output_path is not None else default_output_path(input_path)
    if output.resolve() == input_path.resolve():
        return Error("The output path must differ from the input path.")
    if output.exists() and (output.is_file() or any(output.iterdir())):
        return Error(f"Output path '{str(output)}' already exists and is not empty; choose another with "
                     f"--output-path, or remove it.")
    return output


def replace_values(original: np.ndarray, new_values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    :return: a copy of `original` with the masked elements taken from `new_values`, rounded and clipped to the range of
    `original`'s data type if it is an integer type.
    """
    result = original.copy()
    values = new_values[mask]
    if np.issubdtype(result.dtype, np.integer):
        limits = np.iinfo(result.dtype)
        values = np.clip(np.rint(values), limits.min, limits.max)
    result[mask] = values.astype(result.dtype)
    return result


def write_image_like(reference: sitk.Image, array: np.ndarray, path: pathlib.Path) -> None:
    image = sitk.GetImageFromArray(array)
    image.CopyInformation(reference)
    for key in reference.GetMetaDataKeys():
        image.SetMetaData(key, reference.GetMetaData(key))
    path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(path))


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
    output = check_output_path(ct_path, output_path)
    if isinstance(output, Error):
        logger.error(output.description)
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
        write_image_like(image, replace_values(volume, result.volume, result.mask), output)
        logger.info(f"Saved inpainted CT to '{str(output)}'. (Image files carry no DICOM UIDs to update.)")

    if mask_path is not None:
        save_mask(result, image, pathlib.Path(mask_path))
    logger.info(f"Done: {len(result.markers)} marker(s) removed; {int(result.mask.sum())} voxels replaced. Output: "
                f"'{str(output)}'.")
    return 0


def load_xray(path: pathlib.Path, dark_markers: bool) -> tuple[np.ndarray, np.ndarray, sitk.Image | None, bool] | Error:
    """
    :return: (the image's values, indexed (row, column), after any modality rescale; pixel spacing (row, column) in mm;
    the SimpleITK image if read from a non-DICOM file, else None; whether the markers are dark in these values)
    """
    if path.suffix.lower() == ".dcm" or pydicom.misc.is_dicom(str(path)):
        try:
            dataset = pydicom.dcmread(path)
        except Exception as e:
            return Error(f"Failed to read DICOM file '{str(path)}': {e}")
        if int(dataset.get("NumberOfFrames", 1)) != 1 or int(dataset.get("SamplesPerPixel", 1)) != 1:
            return Error(f"DICOM file '{str(path)}' is not a single-frame, single-sample image.")
        values = (dataset.pixel_array.astype(np.float64) * float(dataset.get("RescaleSlope", 1.0)) +
                  float(dataset.get("RescaleIntercept", 0.0)))
        spacing = None
        for keyword in ("ImagerPixelSpacing", "PixelSpacing"):
            if keyword in dataset:
                spacing = np.array([float(e) for e in dataset[keyword].value], dtype=np.float64)
                logger.info(f"Using {keyword} = {spacing.tolist()} mm (row, column).")
                break
        if spacing is None:
            logger.warning("The X-ray has no pixel spacing; assuming 1 mm. Lengths given in mm are then in pixels.")
            spacing = np.ones(2)
        if not dark_markers and dataset.get("PixelIntensityRelationshipSign") == 1:
            logger.info("PixelIntensityRelationshipSign is +1 (higher values are more X-ray intensity), so the markers "
                        "are taken to be dark.")
            dark_markers = True
        return values, spacing, None, dark_markers
    image = load_image_file(path)
    if isinstance(image, Error):
        return image
    if image.GetNumberOfComponentsPerPixel() != 1:
        return Error(f"Expected a scalar image; got {image.GetNumberOfComponentsPerPixel()} components per pixel.")
    if image.GetDimension() == 3 and image.GetSize()[2] == 1:
        image = image[:, :, 0]
    if image.GetDimension() != 2:
        return Error(f"Expected a 2D image; got size {image.GetSize()}.")
    spacing = np.array(image.GetSpacing()[::-1], dtype=np.float64)  # sitk is (x, y); the array is (row, column)
    return sitk.GetArrayFromImage(image), spacing, image, dark_markers


def main_xray(  #
        *,  #
        xray_path: str,  #
        output_path: str | None,  #
        params: XrayInpaintParameters,  #
        dark_markers: bool,  #
        mask_path: str | None,  #
) -> int:
    xray_path = pathlib.Path(xray_path)
    if not xray_path.is_file():
        logger.error(f"X-ray file '{str(xray_path)}' does not exist.")
        return 1
    output = check_output_path(xray_path, output_path)
    if isinstance(output, Error):
        logger.error(output.description)
        return 1
    loaded = load_xray(xray_path, dark_markers)
    if isinstance(loaded, Error):
        logger.error(f"Failed to load X-ray: {loaded.description}")
        return 1
    values, spacing, sitk_image, dark = loaded
    logger.info(f"Loaded X-ray of size (rows, columns) = {values.shape}; value range [{values.min()}, "
                f"{values.max()}]{'; markers taken to be dark' if dark else ''}.")
    sign = -1.0 if dark else 1.0  # the algorithm expects bright markers
    marker_threshold = None if params.marker_threshold is None else sign * params.marker_threshold
    result: XrayInpaintResult = remove_fiducials_2d(sign * values, spacing,
                                                    params=dataclasses.replace(params, marker_threshold=marker_threshold))
    if not result.markers:
        logger.error(f"No disc-shaped markers found {'below' if dark else 'above'} {sign * result.threshold:g}; "
                     f"nothing to do.")
        return 1
    new_values = sign * result.image.astype(np.float64)

    if sitk_image is None:
        # --- DICOM ---
        description = (f"Fiducial markers removed by inpainting (reg23_experiments.inpaint_fiducials): "
                       f"{len(result.markers)} disc-shaped marker(s) {'below' if dark else 'above'} "
                       f"{sign * result.threshold:g} replaced to {params.mask_margin:g} mm beyond their edges.")
        uid_entropy = f"reg23_experiments.inpaint_fiducials.xray;{params};threshold={result.threshold:.6g}"
        saved = save_derived_dicom_images(source_paths=[xray_path], output_paths=[output], values=new_values[None],
                                          changed=result.mask[None], derivation_description=description,
                                          uid_entropy=uid_entropy, keep_series_uid=True,
                                          keep_sop_instance_uids=True)
        if isinstance(saved, Error):
            logger.error(f"Failed to save the new X-ray: {saved.description}")
            return 1
    else:
        # --- image file ---
        original = sitk.GetArrayFromImage(sitk_image)
        write_image_like(sitk_image, replace_values(original, new_values, result.mask), output)
        logger.info(f"Saved inpainted X-ray to '{str(output)}'. (Image files carry no DICOM UIDs to update.)")

    if mask_path is not None:
        mask_image = sitk.GetImageFromArray(result.mask.astype(np.uint8))
        if sitk_image is not None:
            mask_image.CopyInformation(sitk_image)
        else:
            mask_image.SetSpacing(spacing[::-1].tolist())
        mask_path = pathlib.Path(mask_path)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        sitk.WriteImage(mask_image, str(mask_path), useCompression=True)
        logger.info(f"Saved mask of replaced pixels to '{str(mask_path)}'.")
    logger.info(f"Done: {len(result.markers)} marker(s) removed; {int(result.mask.sum())} pixels replaced. Output: "
                f"'{str(output)}'.")
    return 0


if __name__ == "__main__":
    _defaults = InpaintParameters()
    _xray_defaults = XrayInpaintParameters()

    parser = argparse.ArgumentParser(  #
        description="Remove high-attenuation fiducial markers (e.g. steel ball bearings) from a CT or a 2D X-ray "
                    "image by inpainting, and save the result as a new image. For DICOM input, each output image "
                    "inherits all the metadata of its source image, including its Series Instance UID, with new SOP "
                    "Instance UIDs.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("-c", "--ct-path", type=str, default=None,  #
        help="A directory containing the CT's DICOM files (or one of its .dcm files), or a single image file (e.g. "
             ".nii.gz, .nrrd, .mha). Spherical markers are removed in 3D.")
    inputs.add_argument("-x", "--xray-path", type=str, default=None,  #
        help="A 2D X-ray image: a single-frame DICOM file, or an image file (e.g. .nrrd, .mha, .png). Circular "
             "(projected spherical) markers are removed in 2D.")
    parser.add_argument("-o", "--output-path", type=str, default=None,  #
        help=f"Where to save the result: a directory for a DICOM CT series, otherwise a file. Must not already exist "
             f"(or be empty). Default: next to the input, with '{_OUTPUT_SUFFIX}' appended to its name.")
    parser.add_argument("-t", "--marker-threshold", type=float, default=None,  #
        help=f"Values above this are taken to belong to markers (below it, for dark X-ray markers). Default: "
             f"{_defaults.marker_threshold_hu} HU for a CT; chosen automatically (Otsu's method) for an X-ray.")
    parser.add_argument("-m", "--mask-path", type=str, default=None,  #
        help="If given, also save a mask of the replaced voxels/pixels to this image file (e.g. mask.nrrd), for "
             "checking.")
    parser.add_argument("-l", "--log-level", type=str, default=None,  #
        help=f"Set the log level; options: [{', '.join(logging._nameToLevel.keys())}]; default = INFO.")
    ct_options = parser.add_argument_group("CT only")
    ct_options.add_argument("-s", "--series-uid", type=str, default=None,  #
        help="The SeriesInstanceUID to process if the directory contains several series; if not given and there are "
             "several, you will be asked to choose.")
    ct_options.add_argument("-r", "--mask-radius", type=float, default=None,  #
        help=f"Radius in mm, around each marker centre, of the region that is replaced. Should cover the marker, its "
             f"blooming and any dark ring around it. Default = {_defaults.mask_radius}.")
    ct_options.add_argument("--min-marker-volume", type=float, default=None,  #
        help=f"Connected regions above the marker threshold with a smaller volume (mm^3) are ignored. Default = "
             f"{_defaults.min_marker_volume}.")
    ct_options.add_argument("--extrusion-axis", type=float, nargs=3, default=None, metavar=("Z", "Y", "X"),  #
        help="Direction (in array order z, y, x) along which the phantom's 3D-printed infill walls are extruded; used "
             "to continue the infill through the inpainted regions. Default: estimated from the CT.")
    xray_options = parser.add_argument_group("X-ray only")
    xray_options.add_argument("--mask-margin", type=float, default=None,  #
        help=f"Distance in mm beyond each marker's measured edge that is also replaced; should cover the edge blur "
             f"and any dark or bright ring from the detector's edge enhancement. Default = "
             f"{_xray_defaults.mask_margin}.")
    xray_options.add_argument("--marker-radius-range", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),  #
        help=f"Only discs with an equivalent radius (mm) in this range are taken to be markers. Default = "
             f"{_xray_defaults.min_marker_radius} {_xray_defaults.max_marker_radius}.")
    xray_options.add_argument("--patch-size", type=float, default=None,  #
        help=f"Half-width in mm of the patches copied to fill each hole. Default = "
             f"{_xray_defaults.patch_half_width}.")
    xray_options.add_argument("--dark-markers", action="store_true",  #
        help="The markers are darker than their surroundings in the stored values. Detected automatically for DICOM "
             "files from PixelIntensityRelationshipSign.")

    args = parser.parse_args()

    ct_only = {"--series-uid": args.series_uid, "--mask-radius": args.mask_radius,
               "--min-marker-volume": args.min_marker_volume, "--extrusion-axis": args.extrusion_axis}
    xray_only = {"--mask-margin": args.mask_margin, "--marker-radius-range": args.marker_radius_range,
                 "--patch-size": args.patch_size, "--dark-markers": args.dark_markers or None}
    misused = [name for name, value in (xray_only if args.ct_path is not None else ct_only).items() if value is not None]
    if misused:
        parser.error(f"{', '.join(misused)} cannot be used with {'--ct-path' if args.ct_path else '--xray-path'}.")

    logs_setup.setup_logger(level=args.log_level)

    if args.ct_path is not None:
        exit(main(  #
            ct_path=args.ct_path,  #
            output_path=args.output_path,  #
            series_uid=args.series_uid,  #
            params=InpaintParameters(**{k: v for k, v in (  #
                ("mask_radius", args.mask_radius),  #
                ("marker_threshold_hu", args.marker_threshold),  #
                ("min_marker_volume", args.min_marker_volume),  #
            ) if v is not None}),  #
            extrusion_axis=args.extrusion_axis,  #
            mask_path=args.mask_path,  #
        ))
    exit(main_xray(  #
        xray_path=args.xray_path,  #
        output_path=args.output_path,  #
        params=XrayInpaintParameters(**{k: v for k, v in (  #
            ("marker_threshold", args.marker_threshold),  #
            ("mask_margin", args.mask_margin),  #
            ("min_marker_radius", None if args.marker_radius_range is None else args.marker_radius_range[0]),  #
            ("max_marker_radius", None if args.marker_radius_range is None else args.marker_radius_range[1]),  #
            ("patch_half_width", args.patch_size),  #
        ) if v is not None}),  #
        dark_markers=args.dark_markers,  #
        mask_path=args.mask_path,  #
    ))
