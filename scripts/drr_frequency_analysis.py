"""
Analyse, per radial frequency band, how much DRRs projected from a full CT volume, from truncated versions of it, and from
the 'difference' volumes (full - truncated; i.e. data only at the top and bottom, zero in the middle) contribute to the
ZNCC with the real X-ray image.

All images are generated with the same geometry/cropping/downsampling as used in the registration experiments, at the
gold-standard transformation saved for the given X-ray, by initialising the experiment DADG with `init_dadg`.

By Parseval's theorem, for mean-subtracted images X (X-ray) and M (DRR) with FTs X_k and M_k,
    ZNCC(X, M) = sum_k Re(X_k M_k*) / (||X|| ||M||),
so summing over the frequencies k in each radial band gives that band's contribution c_M(band) to the ZNCC; the
contributions over all bands sum to the ZNCC (of the windowed images, when a window is applied).

Truncation is applied by zeroing the top and bottom slices of the volume (the same slices that `apply_truncation`
removes), rather than by slicing them off, so that all volumes have identical size and position. Since DRR projection,
mean-subtraction, windowing and the FFT are all linear, F = T + D at every frequency for the full (F), truncated (T)
and difference (D) DRRs. Hence the un-normalised numerators n_M(band) = sum_band Re(X_k M_k*) satisfy
    n_T(band) + n_D(band) = n_F(band),
which is used for the 'share of full' plot.

Run from the repository root, e.g.:
    uv run python scripts/drr_frequency_analysis.py -p <CT directory> -x <X-ray DICOM file>
"""
import argparse
import itertools
import pathlib
import pprint

import matplotlib
import numpy as np
import torch

from reg23_experiments.data.structs import Error, Transformation
from reg23_experiments.experiments.experiment_set_config import Constant, ExperimentSetConfig
from reg23_experiments.experiments.reg_experiment import ImageSpecificConfigurations, init_dadg
from reg23_experiments.experiments.reg_experiment._dadg_updaters import batched
from reg23_experiments.io.sitk import DCMSeriesInfo, find_ct_series
from reg23_experiments.ops import volume as volume_ops
from reg23_experiments.ops.data_manager import args_from_dadg, data_manager
from reg23_experiments.ops.optimisation import mapping_transformation_to_parameters
from reg23_experiments.utils import logs_setup

plt = None  # matplotlib.pyplot; imported in `__main__` once the backend has been chosen


# ----------------------------------------------------------------------------------------------------------------------
# Data generation
# ----------------------------------------------------------------------------------------------------------------------

def get_or_raise(name: str):
    value = data_manager().get(name)
    if isinstance(value, Error):
        raise RuntimeError(f"Failed to get '{name}' from the DADG: {value.description}")
    return value


def choose_ct_series_uid(ct_path: pathlib.Path, ct_series_uid: str | None) -> str:
    series: dict[str, DCMSeriesInfo] | Error = find_ct_series(ct_path)
    if isinstance(series, Error):
        raise RuntimeError(f"Failed to find CT series at '{ct_path}': {series.description}")
    if not series:
        raise RuntimeError(f"No CT series found at '{ct_path}'.")
    if ct_series_uid is not None:
        if ct_series_uid not in series:
            raise RuntimeError(f"CT series '{ct_series_uid}' not found at '{ct_path}'; found {list(series.keys())}.")
        return ct_series_uid
    if len(series) > 1:
        raise RuntimeError(f"Multiple CT series found at '{ct_path}'; specify one with --ct-series-uid:\n"
                           f"{pprint.pformat({k: v.slice_count for k, v in series.items()})}")
    return next(iter(series))


def initialise(*, ct_path: pathlib.Path, ct_series_uid: str, xray_path: pathlib.Path, downsample_level: int,
               cache_directory: str, device: torch.device) -> None:
    image_specific_config = ImageSpecificConfigurations.load()
    if isinstance(err := image_specific_config.check_xray_path(ct_series_uid=ct_series_uid, xray_path=xray_path),
                  Error):
        raise RuntimeError(f"Invalid X-ray path '{xray_path}': {err.description}")

    config = ExperimentSetConfig({  #
        "ct_path": Constant(str(ct_path)),  #
        "ct_series_uid": Constant(ct_series_uid),  #
        "xray_path": Constant(str(xray_path)),  #
    }, dependent_variables=[])
    if isinstance(err := init_dadg(config=config, image_specific_config=image_specific_config,
                                   cache_directory=cache_directory, device=device), Error):
        raise RuntimeError(f"Failed to initialise DADG: {err.description}")

    if isinstance(err := data_manager().set_multiple(  #
            xray_path=str(xray_path),  #
            downsample_level=downsample_level,  #
            truncation_percent=0,  #
            filter_method="none",  #
            lowpass_threshold=1.0,  #
            highpass_threshold=1.0,  #
            further_cropping=None,  # only the cropping saved for the X-ray is applied
    ), Error):
        raise RuntimeError(f"Failed to set DADG values: {err.description}")


def truncation_mask(n_slices: int, truncation_percent: int, device: torch.device) -> torch.Tensor:
    """
    A boolean mask of size (n_slices,) that is True for the slices kept by `apply_truncation`.
    """
    top_bottom_chop = int(round(0.5 * 0.01 * float(truncation_percent) * float(n_slices)))
    mask = torch.zeros(n_slices, dtype=torch.bool, device=device)
    mask[top_bottom_chop:max(top_bottom_chop + 1, n_slices - top_bottom_chop)] = True
    return mask


def project(vol: torch.Tensor, parameters: torch.Tensor, downsample_level: int) -> torch.Tensor:
    """
    Project a DRR through the given full-resolution volume (same size and spacing as the loaded CT), using exactly the
    projection used for the moving images in the registration experiments.
    """
    if downsample_level > 0:
        vol = volume_ops.downsample_trilinear_antialiased(vol, scale_factor=0.5 ** float(downsample_level))
    res = args_from_dadg(names_left=["parameters", "ct_volumes"])(batched.project_moving_images.function)(  #
        parameters=parameters,  #
        ct_volumes=[vol] * (downsample_level + 1),  #
    )
    if isinstance(res, Error):
        raise RuntimeError(f"Failed to project DRR: {res.description}")
    return res["moving_images"][0]


# ----------------------------------------------------------------------------------------------------------------------
# Frequency analysis
# ----------------------------------------------------------------------------------------------------------------------

class RadialBands:
    """
    FTs of same-size images and sums over radial frequency bands, with frequencies in cycles/mm.
    """

    def __init__(self, size: torch.Size, spacing: torch.Tensor, *, window: bool, device: torch.device):
        h, w = size
        self.window = window
        self.hann = (torch.hann_window(h, periodic=False, device=device, dtype=torch.float64).unsqueeze(1) *
                     torch.hann_window(w, periodic=False, device=device, dtype=torch.float64).unsqueeze(0))
        # `spacing` is (x, y)
        fx = torch.fft.fftfreq(w, d=spacing[0].item(), device=device, dtype=torch.float64)
        fy = torch.fft.fftfreq(h, d=spacing[1].item(), device=device, dtype=torch.float64)
        fy, fx = torch.meshgrid(fy, fx, indexing="ij")
        radii = (fx.square() + fy.square()).sqrt()
        # bands of equal width, up to the lower of the two Nyquist frequencies
        self.n_bands = min(h, w) // 2
        self.f_max = min(0.5 / spacing[0].item(), 0.5 / spacing[1].item())
        edges = torch.linspace(0.0, self.f_max, self.n_bands + 1, device=device, dtype=torch.float64)
        self.band_centres = (0.5 * (edges[1:] + edges[:-1])).cpu().numpy()
        self.band_index = torch.bucketize(radii, edges[1:-1])  # values in [0, n_bands - 1]
        self.in_range = radii <= self.f_max

    def ft(self, image: torch.Tensor) -> torch.Tensor:
        image = image.to(dtype=torch.float64)
        image = image - image.mean()
        if self.window:
            image = image * self.hann
        return torch.fft.fft2(image, norm="ortho")

    def band_sum(self, values: torch.Tensor) -> np.ndarray:
        m = self.in_range
        return torch.bincount(self.band_index[m], weights=values[m], minlength=self.n_bands).cpu().numpy()


class ZnccBands:
    """
    Per-band ZNCC contributions of a DRR M against the X-ray X:
        numerator    n_M = sum_band Re(X M*)
        contribution c_M = n_M / (||X|| ||M||)
    """

    def __init__(self, bands: RadialBands, F_xray: torch.Tensor, F_drr: torch.Tensor):
        self.numerator = bands.band_sum((F_xray * F_drr.conj()).real)
        norms = (F_xray.abs().square().sum().sqrt() * F_drr.abs().square().sum().sqrt()).item()
        self.contribution = self.numerator / norms
        self.zncc = float(self.contribution.sum())


# ----------------------------------------------------------------------------------------------------------------------
# Plotting
# ----------------------------------------------------------------------------------------------------------------------

def level_colour(i: int, n: int):
    return matplotlib.colormaps["plasma"](0.1 + 0.75 * i / max(1, n - 1))


FULL_STYLE = dict(color="black", linewidth=2)


def series(full: ZnccBands, levels: list[tuple[int, ZnccBands, ZnccBands]], *, which: str = "both"):
    """
    Yields (label, ZnccBands, style) for the full DRR and the truncated and/or difference DRRs.
    """
    n = len(levels)
    for i, (p, t, d) in enumerate(levels):
        if which in ("both", "truncated"):
            yield f"truncated {p}%", t, dict(color=level_colour(i, n))
        if which in ("both", "difference"):
            yield f"difference {p}%", d, dict(color=level_colour(i, n), linestyle="--")


def finish(fig, axes, *, title: str, path: pathlib.Path, show: bool, xscale: str):
    for ax in np.atleast_1d(axes).flat:
        ax.set_xscale(xscale)
        ax.set_xlabel("radial frequency (cycles/mm)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize="small")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    if not show:
        plt.close(fig)


def plot_contributions(*, f, full, levels, out, show, xscale, suffix):
    # linear, symlog and log|.| y-scales
    linthresh = 1e-3 * np.abs(full.contribution).max()
    for yscale in ["linear", "symlog", "abslog"]:
        fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
        all_series = [("full", full, FULL_STYLE)] + list(series(full, levels))
        for label, z, style in all_series:
            y = np.abs(z.contribution) if yscale == "abslog" else z.contribution
            ax.plot(f, y, label=f"{label} (ZNCC {z.zncc:.3f})", **style)
            if yscale == "abslog":
                neg = z.contribution < 0.0
                ax.scatter(f[neg], y[neg], marker="o", facecolors="none", edgecolors=style["color"], s=14)
        if yscale == "symlog":
            ax.set_yscale("symlog", linthresh=linthresh)
            ax.axhline(0.0, color="grey", linewidth=0.5)
        elif yscale == "abslog":
            ax.set_yscale("log")
        else:
            ax.axhline(0.0, color="grey", linewidth=0.5)
        ax.set_ylabel("|ZNCC contribution|  (open circles: negative)" if yscale == "abslog" else "ZNCC contribution")
        finish(fig, ax, title=f"ZNCC(X-ray, DRR) contribution per radial band — {yscale} y{suffix}",
               path=out / f"01_contribution_{yscale}_{xscale}x.png", show=show, xscale=xscale)


def plot_cumulative(*, f, full, levels, out, show, xscale, suffix):
    fig, ax = plt.subplots(figsize=(11, 6.5), layout="constrained")
    for label, z, style in [("full", full, FULL_STYLE)] + list(series(full, levels)):
        ax.plot(f, np.cumsum(z.contribution), label=f"{label} (ZNCC {z.zncc:.3f})", **style)
    ax.axhline(0.0, color="grey", linewidth=0.5)
    ax.set_ylabel("cumulative ZNCC, low to high frequency")
    finish(fig, ax, title=f"Cumulative ZNCC(X-ray, DRR) over radial frequency{suffix}",
           path=out / f"02_cumulative_{xscale}x.png", show=show, xscale=xscale)


def plot_ratios(*, f, full, levels, out, show, xscale, suffix):
    """
    Per band, relative to the full DRR:
     - c_M / c_F: ratio of (normalised) ZNCC contributions; 1 = the DRR agrees with the full DRR in this band
     - n_M / n_F: the DRR's share of the full DRR's (un-normalised) agreement with the X-ray; truncated + difference = 1
    """
    for (name, attr, ylabel, note), yscale in itertools.product([  #
        ("ratio", "contribution", "$c_M / c_{full}$", "ratio of normalised ZNCC contributions"),  #
        ("share", "numerator", "$n_M / n_{full}$", "share of full DRR's un-normalised contribution (T + D = 1)"),  #
    ], ["linear", "symlog"]):
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5), layout="constrained", sharey=True)
        for ax, which in zip(axes, ["truncated", "difference"]):
            for label, z, style in series(full, levels, which=which):
                ax.plot(f, getattr(z, attr) / getattr(full, attr), label=label, **style)
            if yscale == "symlog":
                ax.set_yscale("symlog", linthresh=1.0)
            else:
                ax.set_ylim(-1.0, 2.0)
            ax.axhline(0.0, color="grey", linewidth=0.8)
            ax.axhline(1.0, color="black", linewidth=0.8, linestyle=":")
            ax.set_ylabel(ylabel)
            ax.set_title(which)
        y_note = "symlog y" if yscale == "symlog" else "linear y, clipped to [-1, 2]"
        finish(fig, axes, title=f"Per-band ZNCC relative to the full DRR: {note}{suffix}\n"
                                f"({y_note}; unstable where the full DRR's contribution is near zero)",
               path=out / f"03_{name}_to_full_{yscale}_{xscale}x.png", show=show, xscale=xscale)


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------

def main(*, ct_path: pathlib.Path, ct_series_uid: str | None, xray_path: pathlib.Path, truncation_percents: list[int],
         downsample_level: int, cache_directory: str, output_dir: pathlib.Path, show: bool):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ct_series_uid = choose_ct_series_uid(ct_path, ct_series_uid)
    initialise(ct_path=ct_path, ct_series_uid=ct_series_uid, xray_path=xray_path, downsample_level=downsample_level,
               cache_directory=cache_directory, device=device)

    transformation_gt: Transformation | None = get_or_raise("transformation_gt")
    if transformation_gt is None:
        raise RuntimeError("No gold-standard transformation available for this X-ray.")
    parameters = mapping_transformation_to_parameters(transformation_gt).unsqueeze(0)

    xray: torch.Tensor = get_or_raise("cropped_target")
    full_volume: torch.Tensor = get_or_raise("untruncated_ct_volume")
    spacing: torch.Tensor = get_or_raise("fixed_image_spacing")
    logger.info(f"Fixed image size = {list(xray.size())}, spacing = {spacing.tolist()} mm")

    # ----- Project DRRs
    with torch.no_grad():
        full = project(full_volume, parameters, downsample_level)
        assert full.size() == xray.size()
        drrs: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        for p in truncation_percents:
            mask = truncation_mask(full_volume.size()[0], p, device).view(-1, 1, 1)
            trunc = project(full_volume * mask, parameters, downsample_level)
            diff = project(full_volume * ~mask, parameters, downsample_level)
            residual = (full - trunc - diff).abs().max().item() / full.abs().max().item()
            logger.info(f"Truncation {p}%: max |full - truncated - difference| / max |full| = {residual:.2e}")
            drrs.append((p, trunc, diff))

    for window in [False, True]:
        out = output_dir / ("hann_window" if window else "no_window")
        out.mkdir(parents=True, exist_ok=True)
        suffix = " (Hann-windowed images)" if window else ""
        bands = RadialBands(full.size(), spacing, window=window, device=device)
        F_xray = bands.ft(xray)
        full_z = ZnccBands(bands, F_xray, bands.ft(full))
        levels = [(p, ZnccBands(bands, F_xray, bands.ft(t)), ZnccBands(bands, F_xray, bands.ft(d))) for p, t, d in
                  drrs]
        logger.info(f"{'Hann' if window else 'No'} window: ZNCC full = {full_z.zncc:.4f}; " + ", ".join(
            f"{p}%: truncated = {t.zncc:.4f}, difference = {d.zncc:.4f}" for p, t, d in levels))

        kwargs = dict(f=bands.band_centres, full=full_z, levels=levels, out=out, show=show, suffix=suffix)
        for xscale in ["log", "linear"]:
            plot_contributions(xscale=xscale, **kwargs)
            plot_cumulative(xscale=xscale, **kwargs)
            plot_ratios(xscale=xscale, **kwargs)

    logger.info(f"Figures saved to '{output_dir}'.")
    if show:
        plt.show()


if __name__ == "__main__":
    logger = logs_setup.setup_logger()

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-p", "--ct-path", type=str, required=True, help="Directory of DICOM CT files.")
    parser.add_argument("--ct-series-uid", type=str, default=None,
                        help="CT series UID; required only if the CT directory contains multiple series.")
    parser.add_argument("-x", "--xray-path", type=str, required=True,
                        help="X-ray DICOM file. Must have a saved gold-standard transformation and reg config.")
    parser.add_argument("-t", "--truncation-percents", type=int, nargs="+", default=[20, 40, 60, 80],
                        help="Truncation percentages to analyse (default: 20 40 60 80).")
    parser.add_argument("-l", "--downsample-level", type=int, default=1,
                        help="Downsample level, as in the registration experiments (default: 1).")
    parser.add_argument("-c", "--cache-directory", type=str, default="cache")
    parser.add_argument("-o", "--output-dir", type=str, default=None,
                        help="Output directory (default: figures/drr_frequency_analysis/<X-ray file name>).")
    parser.add_argument("-s", "--show", action="store_true", help="Also show the figures interactively.")
    args = parser.parse_args()

    matplotlib.use("QtAgg" if args.show else "Agg")
    import matplotlib.pyplot as plt

    xray_path = pathlib.Path(args.xray_path)
    main(  #
        ct_path=pathlib.Path(args.ct_path),  #
        ct_series_uid=args.ct_series_uid,  #
        xray_path=xray_path,  #
        truncation_percents=args.truncation_percents,  #
        downsample_level=args.downsample_level,  #
        cache_directory=args.cache_directory,  #
        output_dir=pathlib.Path(args.output_dir) if args.output_dir is not None else pathlib.Path(
            "figures/drr_frequency_analysis") / xray_path.name,  #
        show=args.show,  #
    )
