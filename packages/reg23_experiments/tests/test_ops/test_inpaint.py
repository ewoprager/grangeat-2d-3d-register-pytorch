import numpy as np

from reg23_experiments.ops.inpaint import InpaintParameters, find_markers, remove_fiducials

_AIR, _SKIN, _WALL, _STEEL = -1000.0, 300.0, 200.0, 3071.0


def _synthetic_phantom() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    A flat slab of 3D-printed 'phantom' occupying y >= 20 mm: a 1 mm thick outer skin, behind which walls at a fixed
    x spacing are extruded along z. An 8 mm steel ball is half-seated in the surface. Some noise is added.

    :return: (volume (z, y, x) in HU, spacing (z, y, x) in mm, ball centre (z, y, x) in mm)
    """
    spacing = np.array([0.7, 0.5, 0.5])
    shape = (64, 80, 80)
    z, y, x = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, spacing)], indexing="ij")
    volume = np.full(shape, _AIR)
    volume[(y >= 20.0) & (y < 21.0)] = _SKIN
    volume[(y >= 21.0) & (np.abs(((x + 2.0) % 6.0) - 3.0) < 0.5)] = _WALL
    centre = np.array([22.0, 20.0, 20.0])
    ball = (z - centre[0]) ** 2 + (y - centre[1]) ** 2 + (x - centre[2]) ** 2 <= 4.0 ** 2
    volume[ball] = _STEEL
    volume += np.random.default_rng(0).normal(0.0, 10.0, shape)
    return volume.astype(np.float32), spacing, centre


def test_find_markers() -> None:
    volume, spacing, centre = _synthetic_phantom()
    markers = find_markers(volume, spacing, InpaintParameters())
    assert len(markers) == 1
    assert np.allclose(markers[0] * spacing, centre, atol=0.2)


def test_remove_fiducials() -> None:
    volume, spacing, centre = _synthetic_phantom()
    original = volume.copy()
    result = remove_fiducials(volume, spacing, extrusion_axis=np.array([1.0, 0.0, 0.0]))

    assert np.array_equal(volume, original)  # the input is not modified
    assert len(result.markers) == 1 and result.markers[0].surface_found
    assert np.allclose(np.abs(result.markers[0].surface_normal), [0.0, 1.0, 0.0], atol=0.05)
    # the marker is gone, and nothing outside the mask changed
    assert result.volume.max() < 1000.0
    assert np.array_equal(result.volume[~result.mask], original[~result.mask])

    z, y, x = np.meshgrid(*[np.arange(n) * s for n, s in zip(volume.shape, spacing)], indexing="ij")
    in_mask = result.mask
    air = in_mask & (y < 18.5)
    skin = in_mask & (y >= 20.0) & (y < 20.75)
    wall = in_mask & (y >= 22.0) & (np.abs(((x + 2.0) % 6.0) - 3.0) < 0.25)
    gap = in_mask & (y >= 22.0) & (np.abs(((x + 2.0) % 6.0) - 3.0) > 1.5)
    assert air.any() and skin.any() and wall.any() and gap.any()
    assert abs(np.median(result.volume[air]) - _AIR) < 100.0
    assert np.median(result.volume[skin]) > 0.5 * (_SKIN + _AIR) + 200.0  # the skin is rebuilt under the marker
    assert np.median(result.volume[wall]) > np.median(result.volume[gap]) + 400.0  # the infill walls continue


def test_estimate_extrusion_axis() -> None:
    volume, spacing, _ = _synthetic_phantom()
    result = remove_fiducials(volume, spacing)  # axis estimated from the volume
    assert abs(result.extrusion_axis[0]) > 0.99  # the walls are extruded along z
    assert result.volume.max() < 1000.0
