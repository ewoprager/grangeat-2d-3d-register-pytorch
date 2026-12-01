import numpy as np

from reg23_experiments.ops.inpaint_xray import XrayInpaintParameters, automatic_threshold, find_disc_markers, \
    remove_fiducials_2d

_SPACING = np.array([0.1, 0.1])
_STEEL = 17000.0
_CENTRE_MM = np.array([20.0, 16.0])  # (row, column)
_RADIUS_MM = 4.0
_EDGE_COLUMNS_MM = (15.0, 15.6)


def _synthetic_xray() -> tuple[np.ndarray, np.ndarray]:
    """
    A 40 x 40 mm X-ray at 0.1 mm spacing: clipped background (0) left of a phantom silhouette at x = 15 mm, which has a
    bright edge line along it; inside, a textured phantom with vertical lattice streaks. A steel disc of radius 4 mm
    sits on the edge line, with a dark undershoot ring around it, and a bright rectangular (not disc-shaped) lead
    letter lies elsewhere. Some noise is added.

    :return: (the image, the same image without the marker and its ring)
    """
    shape = (400, 400)
    row, column = np.meshgrid(*[np.arange(n) * s for n, s in zip(shape, _SPACING)], indexing="ij")
    truth = np.where(column >= _EDGE_COLUMNS_MM[0], 1500.0 + 300.0 * np.cos(2.0 * np.pi * column / 1.2), 0.0)
    truth[(column >= _EDGE_COLUMNS_MM[0]) & (column < _EDGE_COLUMNS_MM[1])] = 4000.0
    truth += np.where(truth > 0.0, np.random.default_rng(0).normal(0.0, 30.0, shape), 0.0)
    image = truth.copy()
    distance = np.hypot(row - _CENTRE_MM[0], column - _CENTRE_MM[1]) - _RADIUS_MM
    image[distance <= 0.0] = _STEEL
    image[(distance > 0.0) & (distance <= 0.6)] -= 400.0  # edge-enhancement undershoot
    image[(row >= 3.0) & (row < 13.0) & (column >= 25.0) & (column < 28.0)] = _STEEL  # lead letter
    return image.astype(np.float32), truth.astype(np.float32)


def test_automatic_threshold() -> None:
    image, _ = _synthetic_xray()
    assert 4000.0 < automatic_threshold(image) < _STEEL


def test_find_disc_markers() -> None:
    image, _ = _synthetic_xray()
    markers = find_disc_markers(image, _SPACING, XrayInpaintParameters(), automatic_threshold(image))
    assert len(markers) == 1  # the lead letter is not a disc
    centre, radius, circularity = markers[0]
    assert np.allclose(centre * _SPACING, _CENTRE_MM, atol=0.05)
    assert abs(radius - _RADIUS_MM) < 0.05
    assert circularity > 0.95


def test_remove_fiducials_2d() -> None:
    image, truth = _synthetic_xray()
    original = image.copy()
    result = remove_fiducials_2d(image, _SPACING)

    assert np.array_equal(image, original)  # the input is not modified
    assert len(result.markers) == 1
    assert result.markers[0].patches_copied > 0
    # only the masked pixels change, and the mask covers the marker and its ring
    assert np.array_equal(result.image[~result.mask], original[~result.mask])
    row, column = np.indices(image.shape) * _SPACING[:, None, None]
    distance = np.hypot(row - _CENTRE_MM[0], column - _CENTRE_MM[1]) - _RADIUS_MM
    assert np.all(result.mask[distance <= 0.6])
    assert not np.any(result.mask[distance > XrayInpaintParameters().mask_margin + 0.1])

    # no steel remains, and the fill is far closer to the truth than a constant fill would be
    inside = result.mask
    assert result.image[inside].max() < 4500.0
    error = np.mean(np.abs(result.image[inside] - truth[inside]))
    assert error < 0.1 * np.mean(np.abs(truth[inside].mean() - truth[inside]))
    # the edge line is continued through the hole, and the clipped background beside it stays clipped
    edge = inside & (column >= _EDGE_COLUMNS_MM[0]) & (column < _EDGE_COLUMNS_MM[1])
    background = inside & (column < _EDGE_COLUMNS_MM[0] - 0.3)
    assert np.median(result.image[edge]) > 3500.0
    assert np.median(result.image[background]) < 100.0


def test_remove_fiducials_2d_nothing_to_do() -> None:
    _, truth = _synthetic_xray()
    result = remove_fiducials_2d(truth, _SPACING, params=XrayInpaintParameters(marker_threshold=10000.0))
    assert result.markers == []
    assert not result.mask.any()
    assert np.array_equal(result.image, truth)
