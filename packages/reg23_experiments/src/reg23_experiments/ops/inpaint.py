"""
Removal of spherical, high-attenuation fiducial markers (e.g. steel ball bearings) from CT volumes by
structure-guided inpainting.

Designed for markers glued onto (or seated in) the outer surface of a phantom, such as a 3D-printed head with a thin
outer skin and an extruded lattice infill. For each marker:

1. The marker is found as a connected component above `InpaintParameters.marker_threshold_hu`. The voxels to replace
   are a sphere of radius `InpaintParameters.mask_radius` around its centroid; this should cover the marker, its
   blooming and any reconstruction-kernel undershoot ring.
2. A height map of the phantom's outer surface is built on a grid in the local tangent plane (outermost phantom voxel
   per column, outside the mask), outliers are rejected, the hole is filled by 2D harmonic interpolation, and the
   result is lightly smoothed.
3. The median intensity-vs-depth profile is taken from an unmasked shell around the mask and evaluated at each masked
   voxel's depth below that surface. This rebuilds the surface skin under the marker with the scanner's own edge blur.
4. The residual (image - profile) is added back: inside the phantom it is interpolated along the infill extrusion
   axis (so lattice walls continue through the hole); above the surface it is a harmonic (Laplace) fill from the mask
   boundary.

If no phantom surface is found near a marker, the masked voxels are simply harmonically interpolated from the mask
boundary.

Only voxels inside the masks are changed.
"""

import dataclasses
import logging
import warnings

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sps
import scipy.sparse.linalg as spla

__all__ = ["InpaintParameters", "MarkerReport", "InpaintResult", "find_markers", "estimate_extrusion_axis",
           "remove_fiducials"]

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class InpaintParameters:
    """
    All lengths in mm, all intensities in HU.
    """
    marker_threshold_hu: float = 1500.0  # voxels above this are treated as marker
    min_marker_volume: float = 20.0  # mm^3; smaller connected components above the threshold are ignored
    mask_radius: float = 5.5  # radius of the sphere of replaced voxels around each marker centroid
    roi_radius: float = 15.0  # radius of the neighbourhood used to model the surroundings of each marker
    shell_thickness: float = 3.5  # thickness of the reference shell just outside the mask
    material_threshold_hu: float = -700.0  # voxels above this are treated as phantom material
    min_material_component: int = 40  # voxels; smaller material components are treated as streak speckle
    height_map_cell: float = 0.4  # grid cell size of the surface height map
    height_map_smoothing: float = 2.5  # Gaussian sigma for smoothing the height map, in grid cells
    skin_depth: float = 0.8  # depth below the fitted surface at which the infill is taken to start
    profile_bin_width: float = 0.15  # bin width of the intensity-vs-depth profile


@dataclasses.dataclass
class MarkerReport:
    centre_voxel: tuple[float, float, float]  # (z, y, x) voxel index of the marker centroid
    voxels_replaced: int
    surface_found: bool
    surface_normal: tuple[float, float, float] | None = None  # (z, y, x), pointing out of the phantom
    surface_roughness: float | None = None  # mm; RMS deviation of surface samples from their local median


@dataclasses.dataclass
class InpaintResult:
    volume: np.ndarray  # float32, HU, same shape as the input
    mask: np.ndarray  # bool, voxels that were replaced
    markers: list[MarkerReport]
    extrusion_axis: np.ndarray  # (z, y, x) unit vector used for the directional interpolation


def find_markers(volume_hu: np.ndarray, spacing: np.ndarray, params: InpaintParameters) -> list[np.ndarray]:
    """
    :param volume_hu: 3D array, indexed (z, y, x), in HU
    :param spacing: voxel spacing (z, y, x) in mm
    :return: list of marker centroids as (z, y, x) voxel coordinates
    """
    above = volume_hu > params.marker_threshold_hu
    labels, n = ndi.label(above)
    if n == 0:
        return []
    indices = range(1, n + 1)
    volumes = ndi.sum(np.ones(volume_hu.shape, dtype=np.int32), labels, indices) * float(np.prod(spacing))
    centroids = ndi.center_of_mass(above, labels, indices)
    return [np.array(c) for c, v in zip(centroids, volumes) if v >= params.min_marker_volume]


def estimate_extrusion_axis(volume_hu: np.ndarray, spacing: np.ndarray, *, exclude: np.ndarray | None = None,
                            slab_fraction: float = 0.4) -> np.ndarray:
    """
    Estimate the common direction along which the walls of an extruded (e.g. 3D-printed) structure run, as the
    eigenvector with the smallest eigenvalue of the gradient structure tensor over the strongest edges. Only a central
    slab of slices is used, to limit memory use.

    :param volume_hu: 3D array, indexed (z, y, x)
    :param spacing: voxel spacing (z, y, x) in mm
    :param exclude: optional bool mask of voxels to ignore (e.g. the markers)
    :param slab_fraction: fraction of the slices (centred) to use
    :return: unit vector (z, y, x), with non-negative z component
    """
    nz = volume_hu.shape[0]
    half = max(int(round(0.5 * slab_fraction * nz)), 2)
    z0, z1 = max(nz // 2 - half, 0), min(nz // 2 + half, nz)
    slab = volume_hu[z0:z1].astype(np.float32)
    smoothed = ndi.gaussian_filter(slab, [0.5, 1.0, 1.0])
    gradient = np.gradient(smoothed, *[float(s) for s in spacing])
    magnitude = np.sqrt(sum(g ** 2 for g in gradient))
    keep = magnitude > np.percentile(magnitude, 90)
    if exclude is not None:
        keep &= ~ndi.binary_dilation(exclude[z0:z1], iterations=3)
    components = [g[keep].astype(np.float64) for g in gradient]
    tensor = np.array([[np.sum(components[i] * components[j]) for j in range(3)] for i in range(3)])
    eigenvalues, eigenvectors = np.linalg.eigh(tensor)
    axis = eigenvectors[:, 0]
    if axis[0] < 0:
        axis = -axis
    logger.info(f"Estimated extrusion axis (z, y, x) = {np.round(axis, 4).tolist()} ("
                f"{np.degrees(np.arccos(min(abs(axis[0]), 1.0))):.1f} degrees from the slice axis); normalised "
                f"structure tensor eigenvalues = {np.round(eigenvalues / eigenvalues.sum(), 4).tolist()}.")
    return axis


def _harmonic_fill(values: np.ndarray, mask: np.ndarray, axis_weights: np.ndarray) -> np.ndarray:
    """
    Solve Laplace's equation for the voxels in `mask`, with Dirichlet boundary conditions from the neighbouring
    unmasked voxels of `values`. Neighbours outside the array are ignored.

    :param axis_weights: coupling weight per array axis (1 / spacing^2 for a physically isotropic Laplacian)
    :return: values for the masked voxels, in the order of `np.argwhere(mask)`
    """
    positions = np.argwhere(mask)
    index = -np.ones(values.shape, dtype=np.int64)
    index[mask] = np.arange(len(positions))
    rows, cols, vals = [], [], []
    rhs = np.zeros(len(positions))
    diagonal = np.zeros(len(positions))
    for ax in range(values.ndim):
        for step in (-1, 1):
            neighbours = positions.copy()
            neighbours[:, ax] += step
            in_bounds = (neighbours[:, ax] >= 0) & (neighbours[:, ax] < values.shape[ax])
            i_ok = np.nonzero(in_bounds)[0]
            neighbours = neighbours[in_bounds]
            diagonal[i_ok] += axis_weights[ax]
            j = index[tuple(neighbours.T)]
            inner = j >= 0
            rows.append(i_ok[inner])
            cols.append(j[inner])
            vals.append(np.full(int(inner.sum()), -axis_weights[ax]))
            rhs[i_ok[~inner]] += axis_weights[ax] * values[tuple(neighbours[~inner].T)]
    laplacian = sps.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(positions), len(positions))
    ) + sps.diags(diagonal)
    return spla.spsolve(laplacian.tocsc(), rhs)


def _tangent_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    t1 = np.cross(normal, a)
    t1 /= np.linalg.norm(t1)
    return t1, np.cross(normal, t1)


def _inpaint_marker(volume: np.ndarray, centre: np.ndarray, spacing: np.ndarray, axis: np.ndarray,
                    params: InpaintParameters) -> tuple[tuple[slice, ...], np.ndarray, np.ndarray, MarkerReport]:
    """
    :return: (ROI slices into the volume, mask within the ROI, new ROI values, report)
    """
    r_mask, r_roi = params.mask_radius, params.roi_radius
    lo = [max(int(np.floor(centre[k] - r_roi / spacing[k])), 0) for k in range(3)]
    hi = [min(int(np.ceil(centre[k] + r_roi / spacing[k])) + 1, volume.shape[k]) for k in range(3)]
    roi_slices = tuple(slice(lo[k], hi[k]) for k in range(3))
    sub = volume[roi_slices].astype(np.float64)
    grids = np.meshgrid(*[(np.arange(lo[k], hi[k]) - centre[k]) * spacing[k] for k in range(3)], indexing="ij")
    P = np.stack(grids, -1)  # mm offsets (z, y, x) from the marker centre
    d = np.linalg.norm(P, axis=-1)
    roi = d <= r_roi
    mask = d <= r_mask
    not_marker = sub < params.marker_threshold_hu  # excludes any other, not yet processed markers
    axis_weights = 1.0 / spacing ** 2

    def report(**kwargs) -> MarkerReport:
        return MarkerReport(centre_voxel=tuple(float(e) for e in np.round(centre, 2)),
                            voxels_replaced=int(mask.sum()), **kwargs)

    # --- phantom material, with streak speckle removed ------------------------------------------------------------
    material = (sub >= params.material_threshold_hu) & not_marker & roi & ~mask
    labels, n = ndi.label(material, structure=np.ones((3, 3, 3)))
    sizes = ndi.sum(np.ones_like(labels), labels, range(1, n + 1))
    material = np.isin(labels, 1 + np.nonzero(sizes >= params.min_material_component)[0])
    material &= d > r_mask + 0.3
    mp = P[material]

    if len(mp) < 50:
        logger.warning(f"No phantom surface found near marker at voxel {np.round(centre, 1).tolist()}; using plain "
                       f"harmonic interpolation.")
        new = sub.copy()
        new[mask] = _harmonic_fill(sub, mask, axis_weights)
        return roi_slices, mask, new, report(surface_found=False)

    # --- local surface normal: initial guess from the material centroid, refined by plane fits ---------------------
    normal = -mp.mean(0)
    normal /= np.linalg.norm(normal)

    def outermost(n_: np.ndarray, cell: float = 0.5):
        t1_, t2_ = _tangent_basis(n_)
        u_, w_, h_ = mp @ t1_, mp @ t2_, mp @ n_
        key = np.floor(u_ / cell).astype(np.int64) * 100003 + np.floor(w_ / cell).astype(np.int64)
        order = np.lexsort((-h_, key))
        first = np.r_[True, key[order][1:] != key[order][:-1]]
        sel = order[first]
        return u_[sel], w_[sel], h_[sel], t1_, t2_

    for _ in range(3):
        u, w, h, t1, t2 = outermost(normal)
        coefficients = np.linalg.lstsq(np.stack([np.ones_like(u), u, w], 1), h, rcond=None)[0]
        normal = normal - coefficients[1] * t1 - coefficients[2] * t2
        normal /= np.linalg.norm(normal)
    t1, t2 = _tangent_basis(normal)

    def frame(Q: np.ndarray):
        return Q @ t1, Q @ t2, Q @ normal

    # --- height map of the outer surface on a tangent-plane grid -----------------------------------------------------
    cell = params.height_map_cell
    ng = int(np.ceil(r_roi / cell))
    gx = np.arange(-ng, ng + 1) * cell
    mu, mw, mh = frame(mp)
    iu = np.round(mu / cell).astype(int) + ng
    iw = np.round(mw / cell).astype(int) + ng
    heights = np.full((2 * ng + 1, 2 * ng + 1), -np.inf)
    np.maximum.at(heights, (iu, iw), mh)
    UU, WW = np.meshgrid(gx, gx, indexing="ij")
    radius = np.hypot(UU, WW)
    known = np.isfinite(heights) & (radius >= r_mask + 0.3) & (radius <= r_roi - 1.5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN windows
        median = ndi.generic_filter(np.where(known, heights, np.nan), np.nanmedian, size=7, mode="constant",
                                    cval=np.nan)
    good = known & (np.abs(heights - median) < 1.0)
    if good.sum() < 10:
        logger.warning(f"Too few surface samples near marker at voxel {np.round(centre, 1).tolist()}; using plain "
                       f"harmonic interpolation.")
        new = sub.copy()
        new[mask] = _harmonic_fill(sub, mask, axis_weights)
        return roi_slices, mask, new, report(surface_found=False)
    roughness = float(np.sqrt(np.mean((heights[good] - median[good]) ** 2)))
    # cells with no usable data take the nearest good value; the hole under the marker is filled harmonically
    _, nearest = ndi.distance_transform_edt(~good, return_indices=True)
    heights_filled = np.where(good, heights, heights[tuple(nearest)])
    hole = ~good & (radius <= r_mask + 2.5)
    heights_filled[hole] = _harmonic_fill(heights_filled, hole, np.ones(2))
    heights_filled = ndi.gaussian_filter(heights_filled, params.height_map_smoothing)

    def depth_of(Q: np.ndarray) -> np.ndarray:
        U, W, H = frame(Q)
        coordinates = np.stack([U / cell + ng, W / cell + ng])
        surface = ndi.map_coordinates(heights_filled, coordinates.reshape(2, -1), order=1, mode="nearest")
        return surface.reshape(U.shape) - H

    depth = depth_of(P)  # > 0 inside the phantom

    # --- intensity-vs-depth profile from the reference shell --------------------------------------------------------
    shell = roi & ~mask & not_marker & (d <= r_mask + params.shell_thickness)
    bw = params.profile_bin_width
    d_min, d_max = depth[mask].min() - bw, depth[mask].max() + bw
    edges = np.arange(np.floor(d_min / bw) * bw, d_max + bw, bw)
    shell_depths, shell_values = depth[shell], sub[shell]
    centres, medians = [], []
    for a in edges[:-1]:
        s = shell_values[(shell_depths >= a) & (shell_depths < a + bw)]
        if s.size >= 5:
            centres.append(a + bw / 2)
            medians.append(np.median(s))
    profile = np.interp(depth, np.array(centres), np.array(medians))

    # --- residual: harmonic fill, and directional interpolation along the extrusion axis inside the phantom ---------
    residual = sub - profile
    r_harmonic = _harmonic_fill(residual, mask, axis_weights)
    residual_filled = residual.copy()
    residual_filled[mask] = r_harmonic
    p = P[mask]
    pe = p @ axis
    disc = np.sqrt(np.maximum(pe ** 2 - (p ** 2).sum(1) + r_mask ** 2, 0.0))
    t_plus, t_minus = -pe + disc + 0.35, -pe - disc - 0.35  # distances to just outside the mask along +/- axis

    def sample(t: np.ndarray) -> np.ndarray:
        q = (p + t[:, None] * axis) / spacing + (centre - np.array(lo))  # ROI voxel coordinates
        return ndi.map_coordinates(residual_filled, q.T, order=1, mode="nearest")

    r_plus, r_minus = sample(t_plus), sample(t_minus)
    # Lattice walls exist only inside the phantom: use only end points that are inside, and apply the directional
    # term only to voxels inside the phantom.
    inside_plus = depth_of(p + t_plus[:, None] * axis) > params.skin_depth
    inside_minus = depth_of(p + t_minus[:, None] * axis) > params.skin_depth
    w_plus, w_minus = inside_plus * (-t_minus), inside_minus * t_plus
    total = w_plus + w_minus
    r_directional = np.where(total > 0, (r_plus * w_plus + r_minus * w_minus) / np.maximum(total, 1e-9), r_harmonic)
    blend = np.clip((depth[mask] - params.skin_depth) / 0.5, 0.0, 1.0)  # 0 at/above the skin, 1 below
    r_final = blend * r_directional + (1.0 - blend) * r_harmonic

    new = sub.copy()
    new[mask] = profile[mask] + r_final
    return roi_slices, mask, new, report(surface_found=True,
                                         surface_normal=tuple(float(e) for e in np.round(normal, 3)),
                                         surface_roughness=round(roughness, 3))


def remove_fiducials(volume_hu: np.ndarray, spacing: np.ndarray, *, params: InpaintParameters = InpaintParameters(),
                     extrusion_axis: np.ndarray | None = None) -> InpaintResult:
    """
    :param volume_hu: 3D array, indexed (z, y, x), in HU
    :param spacing: voxel spacing (z, y, x) in mm
    :param params: algorithm parameters
    :param extrusion_axis: (z, y, x) direction of the phantom's extruded infill; estimated from the volume if None
    :return: the inpainted volume, the mask of replaced voxels, per-marker reports and the extrusion axis used
    """
    spacing = np.asarray(spacing, dtype=np.float64)
    if volume_hu.ndim != 3 or spacing.shape != (3,):
        raise ValueError(f"Expected a 3D volume and 3 spacings; got shapes {volume_hu.shape} and {spacing.shape}.")
    out = volume_hu.astype(np.float32, copy=True)
    full_mask = np.zeros(volume_hu.shape, dtype=bool)
    centres = find_markers(out, spacing, params)
    logger.info(f"Found {len(centres)} marker(s) above {params.marker_threshold_hu} HU.")
    if extrusion_axis is None:
        above = out > params.marker_threshold_hu
        extrusion_axis = estimate_extrusion_axis(out, spacing, exclude=above)
    else:
        extrusion_axis = np.asarray(extrusion_axis, dtype=np.float64)
        extrusion_axis = extrusion_axis / np.linalg.norm(extrusion_axis)
    reports: list[MarkerReport] = []
    for centre in centres:
        roi_slices, mask, new, report = _inpaint_marker(out, centre, spacing, extrusion_axis, params)
        out[roi_slices][mask] = new[mask]
        full_mask[roi_slices] |= mask
        reports.append(report)
        logger.info(f"Inpainted marker: {report}")
    return InpaintResult(volume=out, mask=full_mask, markers=reports, extrusion_axis=extrusion_axis)
