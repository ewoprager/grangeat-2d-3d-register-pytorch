"""
Removal of circular, high-attenuation fiducial markers (e.g. the projections of steel ball bearings) from 2D X-ray
images by exemplar-based inpainting. The 2D counterpart of `reg23_experiments.ops.inpaint`.

The image is expected in an attenuation-like convention, in which the markers are bright (as for a DICOM image with
`PixelIntensityRelationship` LOG and `PixelIntensityRelationshipSign` -1); invert it first otherwise.

1. Markers are found as connected components above a threshold (by default chosen automatically by Otsu's method)
   that are close to discs (`XrayInpaintParameters.min_circularity`) of a plausible radius. Other bright objects,
   such as lead side markers and collimator edges, are ignored. Each marker's radius is measured, since projected
   markers vary in size with magnification. The pixels to replace are a disc of the marker's radius plus
   `XrayInpaintParameters.mask_margin`, which should cover the edge blur and any dark undershoot ring left by the
   detector's edge enhancement.
2. Each hole is filled by exemplar-based inpainting (Criminisi, Pérez and Toyama, "Region filling and object removal
   by exemplar-based image inpainting", IEEE TIP 2004): working inwards from the hole's edge, the patch centred on
   the edge pixel of highest priority is completed by copying from the best-matching fully known patch nearby.
   Priority favours patches that are mostly known and where a strong edge meets the hole, so edges crossing the hole
   (e.g. phantom outlines) are continued, and the image's own texture and noise (e.g. a 3D-printed infill lattice)
   are reproduced. Two changes from the original method suit these images:
   - Matching also weakly penalises the copied pixels' difference from a smooth (harmonic) fill of the hole. This
     breaks the ties that otherwise arise in flat regions (e.g. clipped background), where any patch matches the known
     pixels and an unrelated edge could be copied in.
   - Source patches exclude a band around every marker's mask, so the remains of the markers' edge rings are not
     copied into the holes.

Only pixels inside the masks are changed.
"""

import dataclasses
import logging

import numpy as np
import scipy.ndimage as ndi

from reg23_experiments.ops.inpaint import _harmonic_fill

__all__ = ["XrayInpaintParameters", "XrayMarkerReport", "XrayInpaintResult", "otsu_threshold", "automatic_threshold",
           "find_disc_markers", "remove_fiducials_2d"]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class XrayInpaintParameters:
    """
    All lengths in mm, in the plane of the image's pixel spacing. Intensities are in the image's own units.
    """
    marker_threshold: float | None = None  # pixels above this are treated as marker; None = automatic (Otsu)
    min_marker_radius: float = 1.0  # discs with a smaller equivalent radius are ignored
    max_marker_radius: float = 10.0  # discs with a larger equivalent radius are ignored
    min_circularity: float = 0.85  # minimum intersection-over-union of a component with its equivalent disc
    mask_margin: float = 1.5  # distance beyond each marker's edge that is also replaced
    source_exclusion: float = 1.0  # distance beyond each marker's mask that is not used as source data
    search_margin: float = 4.0  # distance beyond the mask within which source patches are searched for
    patch_half_width: float = 0.4  # patches are squares of side 2 * this + 1 pixel
    smoothness_weight: float = 0.05  # weight, per pixel, of the copied pixels' squared difference from the smooth fill


@dataclasses.dataclass
class XrayMarkerReport:
    centre_pixel: tuple[float, float]  # (row, column)
    radius: float  # mm; equivalent radius of the thresholded marker
    circularity: float
    pixels_replaced: int
    patches_copied: int  # 0 if the hole was filled smoothly, for lack of source patches


@dataclasses.dataclass
class XrayInpaintResult:
    image: np.ndarray  # float32, same shape as the input
    mask: np.ndarray  # bool, pixels that were replaced
    markers: list[XrayMarkerReport]
    threshold: float  # the marker threshold used


def otsu_threshold(values: np.ndarray, bins: int = 1024) -> float:
    histogram, edges = np.histogram(values, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight_0 = np.cumsum(histogram).astype(np.float64)
    weight_1 = weight_0[-1] - weight_0
    cumulative = np.cumsum(histogram * centres)
    mean_0 = cumulative / np.maximum(weight_0, 1.0)
    mean_1 = (cumulative[-1] - cumulative) / np.maximum(weight_1, 1.0)
    return float(centres[np.argmax(weight_0 * weight_1 * (mean_0 - mean_1) ** 2)])


def automatic_threshold(image: np.ndarray) -> float:
    """
    Otsu's threshold over the pixels above the image minimum (so that a large, clipped background does not dominate).
    """
    values = image[image > image.min()]
    return otsu_threshold(values if values.size else image.ravel())


def _refine_component(image: np.ndarray, labels: np.ndarray, label: int, slices: tuple[slice, slice],
                      spacing: np.ndarray, band: tuple[float, float] = (0.5, 1.0)) -> tuple[
    np.ndarray, tuple[slice, slice]] | None:
    """
    Re-threshold a component found by a global threshold at its local half maximum: half-way between its own plateau
    (median value) and its surroundings (median of a band `band` mm outside it). This places the edge consistently
    whatever the global threshold, and detaches neighbouring structures that only just crossed the global threshold.

    :return: (the refined component, filled, within the returned slices), or None if it vanishes
    """
    pad = [int(np.ceil(band[1] / s)) + 1 for s in spacing]
    window = tuple(slice(max(s.start - p, 0), min(s.stop + p, n)) for s, p, n in zip(slices, pad, image.shape))
    sub = image[window]
    component = ndi.binary_fill_holes(labels[window] == label)
    outside = ndi.distance_transform_edt(~component, sampling=spacing)
    surroundings = (outside > band[0]) & (outside <= band[1])
    if not np.any(surroundings):
        return component[tuple(slice(s.start - w.start, s.stop - w.start) for s, w in zip(slices, window))], slices
    local_threshold = 0.5 * (float(np.median(sub[component])) + float(np.median(sub[surroundings])))
    refined_labels, _ = ndi.label(sub > local_threshold)
    # keep the refined component that overlaps the original most
    overlap = np.bincount(refined_labels[component], minlength=refined_labels.max() + 1)
    overlap[0] = 0
    if overlap.max() == 0:
        return None
    refined = ndi.binary_fill_holes(refined_labels == int(np.argmax(overlap)))
    return refined, window


def find_disc_markers(image: np.ndarray, spacing: np.ndarray, params: XrayInpaintParameters, threshold: float) -> list[
    tuple[np.ndarray, float, float]]:
    """
    :param image: 2D array, indexed (row, column), with the markers bright
    :param spacing: pixel spacing (row, column) in mm
    :return: list of (centre as (row, column) pixel coordinates, equivalent radius in mm, circularity)
    """
    labels, n = ndi.label(image > threshold)
    markers = []
    for i, slices in enumerate(ndi.find_objects(labels)):
        component = _refine_component(image, labels, i + 1, slices, spacing)
        if component is None:
            continue
        component, slices = component
        area = float(component.sum()) * float(np.prod(spacing))
        radius = float(np.sqrt(area / np.pi))
        if not params.min_marker_radius <= radius <= params.max_marker_radius:
            continue
        centre_local = np.array(ndi.center_of_mass(component))
        rows, columns = np.indices(component.shape)
        disc = np.hypot((rows - centre_local[0]) * spacing[0], (columns - centre_local[1]) * spacing[1]) <= radius
        # the disc may extend beyond the bounding box; its full area is used for the union
        disc_area = np.pi * radius ** 2 / float(np.prod(spacing))
        intersection = float(np.count_nonzero(disc & component))
        circularity = intersection / (float(component.sum()) + disc_area - intersection)
        if circularity < params.min_circularity:
            continue
        centre = centre_local + np.array([s.start for s in slices], dtype=np.float64)
        markers.append((centre, radius, circularity))
    return markers


def exemplar_inpaint(image: np.ndarray, hole: np.ndarray, source: np.ndarray, smooth: np.ndarray, *, half: int,
                     smoothness_weight: float) -> tuple[np.ndarray, int]:
    """
    Exemplar-based inpainting (Criminisi et al. 2004), with a weak penalty on the copied pixels' difference from a
    smooth estimate.

    :param image: 2D float array
    :param hole: bool array of the pixels to fill
    :param source: bool array of the pixels that may be copied from (whole patches only); must exclude `hole`
    :param smooth: a smooth estimate of the image in the hole (other values are ignored)
    :param half: patches are (2 * half + 1) square
    :param smoothness_weight: weight of the squared difference of each copied pixel from `smooth`, relative to that of
    each known pixel from the target
    :return: (the filled image, the number of patches copied); if there are no complete source patches, the hole is
    filled from `smooth` and 0 is returned
    """
    out = image.astype(np.float64, copy=True)
    out[hole] = 0.0
    side = 2 * half + 1
    unknown = hole.copy()
    candidates = ndi.binary_erosion(source & ~hole, np.ones((side, side), dtype=bool), border_value=0)
    candidate_rows, candidate_columns = np.nonzero(candidates)
    if candidate_rows.size == 0:
        out[hole] = smooth[hole]
        return out, 0
    height, width = out.shape
    confidence = (~hole).astype(np.float64)
    alpha = float(np.ptp(out[~hole])) if np.any(~hole) else 1.0
    alpha = alpha if alpha > 0.0 else 1.0
    # Isophote strength across the hole's edge: the gradient outer product averaged over each patch's known pixels
    # (gradients only where all neighbours are known), from which the RMS of (isophote . normal) follows for any normal.
    # This is sign-free, so the opposite gradients on the two sides of a bright line do not cancel.
    gradient_ok = ndi.binary_erosion(~hole, np.ones((3, 3), dtype=bool), border_value=0).astype(np.float64)
    g_r, g_c = np.gradient(np.where(hole, 0.0, out))
    count = ndi.uniform_filter(gradient_ok, side, mode="constant") + 1e-12
    j_rr, j_rc, j_cc = (ndi.uniform_filter(product * gradient_ok, side, mode="constant") / count
                        for product in (g_r * g_r, g_r * g_c, g_c * g_c))
    copies = 0
    while unknown.any():
        known = ~unknown
        front_rows, front_columns = np.nonzero(unknown & ndi.binary_dilation(known))
        confidence_term = ndi.uniform_filter(confidence * known, side, mode="constant")[front_rows, front_columns]
        normal_r, normal_c = np.gradient(ndi.gaussian_filter(unknown.astype(np.float64), 1.0))
        n_r, n_c = normal_r[front_rows, front_columns], normal_c[front_rows, front_columns]
        n_norm2 = n_r ** 2 + n_c ** 2 + 1e-24
        # isophote = (-g_c, g_r), so (isophote . n)^2 = (g_r n_c - g_c n_r)^2
        isophote_normal_2 = (n_c ** 2 * j_rr[front_rows, front_columns] -
                             2.0 * n_r * n_c * j_rc[front_rows, front_columns] +
                             n_r ** 2 * j_cc[front_rows, front_columns]) / n_norm2
        data_term = np.sqrt(np.maximum(isophote_normal_2, 0.0)) / alpha
        priority = confidence_term * (data_term + 1e-3)
        i = int(np.argmax(priority))
        r, c = int(front_rows[i]), int(front_columns[i])

        # Target patch: known pixels to match, unknown pixels compared weakly with the smooth estimate
        r0, c0 = r - half, c - half
        pr0, pc0, pr1, pc1 = max(r0, 0), max(c0, 0), min(r0 + side, height), min(c0 + side, width)
        window = (slice(pr0, pr1), slice(pc0, pc1))
        local = (slice(pr0 - r0, pr1 - r0), slice(pc0 - c0, pc1 - c0))
        known_weight = np.zeros((side, side))
        target = np.zeros((side, side))
        known_weight[local] = known[window]
        unknown_weight = np.zeros((side, side))
        unknown_weight[local] = smoothness_weight * unknown[window]
        target[local] = np.where(known[window], out[window], smooth[window])
        total_weight = known_weight + unknown_weight
        # weighted SSD for every candidate centre, up to a constant: sum w S^2 - 2 sum w T S
        ssd = (ndi.correlate(out ** 2, total_weight, mode="constant")[candidate_rows, candidate_columns] -
               2.0 * ndi.correlate(out, total_weight * target, mode="constant")[candidate_rows, candidate_columns])
        best = int(np.argmin(ssd))
        q_r, q_c = int(candidate_rows[best]), int(candidate_columns[best])
        source_patch = out[q_r - half:q_r + half + 1, q_c - half:q_c + half + 1][local]
        fill = unknown[window]
        out[window][fill] = source_patch[fill]
        confidence[window][fill] = confidence_term[i]
        unknown[window][fill] = False
        copies += 1
    return out, copies


def _inpaint_marker(image: np.ndarray, known: np.ndarray, source_allowed: np.ndarray, centre: np.ndarray,
                    mask_radius: float, spacing: np.ndarray, params: XrayInpaintParameters) -> tuple[
    tuple[slice, slice], np.ndarray, np.ndarray, int]:
    """
    :param known: bool array; pixels that hold image data (i.e. outside every marker mask)
    :param source_allowed: bool array; pixels that may be copied from
    :return: (ROI slices into the image, mask within the ROI, new values for the masked pixels, patches copied)
    """
    r_roi = mask_radius + params.search_margin
    lo = [max(int(np.floor(centre[k] - r_roi / spacing[k])), 0) for k in range(2)]
    hi = [min(int(np.ceil(centre[k] + r_roi / spacing[k])) + 1, image.shape[k]) for k in range(2)]
    roi_slices = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))
    sub = image[roi_slices].astype(np.float64)
    sub_known = known[roi_slices]
    rows, columns = np.indices(sub.shape)
    mask = np.hypot((rows + lo[0] - centre[0]) * spacing[0], (columns + lo[1] - centre[1]) * spacing[1]) <= mask_radius

    # Smooth estimate of this hole and of any other marker's pixels within the ROI
    unknown = mask | ~sub_known
    smooth = sub.copy()
    smooth[unknown] = _harmonic_fill(sub, unknown, 1.0 / spacing ** 2)
    # Other markers' pixels are given their smooth estimate, so they do not distort the matching
    sub = np.where(sub_known, sub, smooth)

    half = max(int(round(params.patch_half_width / float(spacing.min()))), 1)
    filled, copies = exemplar_inpaint(sub, mask, source_allowed[roi_slices] & sub_known & ~mask, smooth, half=half,
                                      smoothness_weight=params.smoothness_weight)
    return roi_slices, mask, filled[mask], copies


def remove_fiducials_2d(image: np.ndarray, spacing: np.ndarray, *,
                        params: XrayInpaintParameters = XrayInpaintParameters()) -> XrayInpaintResult:
    """
    :param image: 2D array, indexed (row, column), with the markers bright
    :param spacing: pixel spacing (row, column) in mm
    :param params: algorithm parameters
    :return: the inpainted image, the mask of replaced pixels, per-marker reports and the threshold used
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    if image.ndim != 2 or spacing.shape != (2,):
        raise ValueError(f"Expected a 2D image and 2 spacings; got shapes {image.shape} and {spacing.shape}.")
    out = image.astype(np.float32, copy=True)
    threshold = automatic_threshold(out) if params.marker_threshold is None else float(params.marker_threshold)
    found = find_disc_markers(out, spacing, params, threshold)
    logger.info(f"Found {len(found)} disc-shaped marker(s) above {threshold:g}"
                f"{' (automatic threshold)' if params.marker_threshold is None else ''}.")

    # All masks first, so that no marker's fill uses pixels of another marker
    rows, columns = np.indices(out.shape, sparse=True)
    full_mask = np.zeros(out.shape, dtype=bool)
    excluded = np.zeros(out.shape, dtype=bool)
    mask_radii = []
    for centre, radius, _ in found:
        mask_radius = radius + params.mask_margin
        mask_radii.append(mask_radius)
        r = int(np.ceil((mask_radius + params.source_exclusion) / spacing.min())) + 1
        window = (slice(max(int(centre[0]) - r, 0), int(centre[0]) + r + 1),
                  slice(max(int(centre[1]) - r, 0), int(centre[1]) + r + 1))
        distance = np.hypot((rows[window[0]] - centre[0]) * spacing[0], (columns[:, window[1]] - centre[1]) * spacing[1])
        full_mask[window] |= distance <= mask_radius
        excluded[window] |= distance <= mask_radius + params.source_exclusion

    reports: list[XrayMarkerReport] = []
    source = out.copy()
    for (centre, radius, circularity), mask_radius in zip(found, mask_radii):
        roi_slices, mask, new_values, copies = _inpaint_marker(source, ~full_mask, ~excluded, centre, mask_radius,
                                                               spacing, params)
        out[roi_slices][mask] = new_values
        if copies == 0:
            logger.warning(f"No source patches near the marker at pixel {np.round(centre, 1).tolist()}; filled it "
                           f"smoothly instead.")
        report = XrayMarkerReport(centre_pixel=(round(float(centre[0]), 2), round(float(centre[1]), 2)),
                                  radius=round(radius, 3), circularity=round(circularity, 3),
                                  pixels_replaced=int(mask.sum()), patches_copied=copies)
        reports.append(report)
        logger.info(f"Inpainted marker: {report}")
    return XrayInpaintResult(image=out, mask=full_mask, markers=reports, threshold=threshold)
