"""Create light-curve products for transient timing analysis.

This module builds binned light curves from individual prepared detector
TTE streams and optionally overlays fitted backgrounds and Bayesian Blocks. Fitted
backgrounds are interpolated onto the plotted light-curve time grid before
being passed to the GDT plotting interface. In BB-overlay mode, all three
curves are summed rates over the timing-detector set (counts/s), rather than
the exposure-weighted average detector rate stored in the BB result.

The plotting operations in this module are diagnostic only and do not modify
the fitted background models or downstream timing and spectral results.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, List

import matplotlib.pyplot as plt
import numpy as np

from gdt.core.background.fitter import BackgroundRates
from gdt.core.binning.unbinned import bin_by_time, bin_by_edges
from gdt.core.data_primitives import TimeBins
from gdt.core.plot.lightcurve import Lightcurve

from .config_loader import burst_output_dir_from_data_dir


@dataclass
class LightcurvePlotResult:

    """Store the products created by the light-curve plotting workflow.

    Attributes:
        phaii (:class:`~gdt.core.phaii.Phaii`, optional): Single-detector PHAII for one-detector selection, else None.
        data_lc (:class:`~gdt.core.data_primitives.TimeBins`): Exposure-aware summed detector light curve.
        lc_bkgd (:class:`~gdt.core.background.primitives.BackgroundRates`,
            optional): Background light curve used for plotting.
        plotter (:class:`~gdt.core.plot.lightcurve.Lightcurve`): GDT plot object.
        mode (str): Plotting mode used for the generated figure.
    """

    phaii: Any
    data_lc: Any
    lc_bkgd: BackgroundRates
    plotter: Any
    mode: str


def _build_data_lightcurve(session, bin_rate: float, time_ref: float = 0.0, *, detectors=None):

    """Build a binned light curve from selected per-detector TTE streams.

    Args:
        session (dict): Shared analysis state containing the preprocessing
            result under ``"prep"``.
        bin_rate (float): Light-curve bin width in seconds.
        time_ref (float): Reference time used to align the bin edges.
        detectors: Optional explicit detector subset; defaults to all prepared detectors.

    Returns:
        tuple: Optional single-detector PHAII and summed rate light curve.
    """

    prep = session["prep"]
    detectors = list(prep.prepared_detectors if detectors is None else detectors)
    if not detectors:
        raise RuntimeError("No selected detector sources for lightcurve plotting")
    phaiis = [det.source_tte.to_phaii(
        bin_by_time, bin_rate, time_ref=time_ref
    ) for det in detectors]
    lightcurves = [phaii.to_lightcurve() for phaii in phaiis]
    # Detector TTE streams can begin/end on different photon bins. Reproject
    # each native count/exposure grid onto their shared interval, respecting
    # fractional edge bins instead of assuming identical detector binning.
    start = max(float(lc.lo_edges[0]) for lc in lightcurves)
    stop = min(float(lc.hi_edges[-1]) for lc in lightcurves)
    if not start < stop:
        raise ValueError("Selected detector light curves have no common interval")
    boundaries = [start, stop]
    for lc in lightcurves:
        boundaries.extend(float(x) for x in lc.lo_edges
                          if start < x < stop)
        boundaries.extend(float(x) for x in lc.hi_edges
                          if start < x < stop)
    grid_edges = np.unique(np.round(boundaries, decimals=10))
    if grid_edges.size < 2 or np.any(np.diff(grid_edges) <= 0):
        raise ValueError("Invalid shared detector light-curve grid")
    rates, exposures = [], []
    for lc in lightcurves:
        native_edges = np.r_[lc.lo_edges[0], lc.hi_edges]
        native_counts = np.asarray(lc.counts, dtype=float)
        native_exposure = np.asarray(lc.exposure, dtype=float)
        if (len(native_edges) != len(native_counts) + 1 or
            np.any(np.diff(native_edges) <= 0) or
            np.any(native_exposure < 0)):
            raise ValueError("Invalid per-detector light-curve data")
        count_cdf = np.r_[0., np.cumsum(native_counts)]
        exposure_cdf = np.r_[0., np.cumsum(native_exposure)]
        counts = np.diff(np.interp(grid_edges, native_edges, count_cdf))
        exposure = np.diff(np.interp(grid_edges, native_edges, exposure_cdf))
        if np.any(exposure <= 0):
            raise ValueError("Nonpositive detector exposure in common interval")
        rates.append(counts / exposure)
        exposures.append(exposure)
    # GDT TimeBins carries one exposure curve; choose a common positive
    # exposure so its displayed data rate is exactly the sum of individual
    # detector rates despite unequal detector deadtimes. Display-only product.
    plot_exposure = np.min(np.stack(exposures), axis=0)
    plot_counts = np.sum(rates, axis=0) * plot_exposure
    data_lc = TimeBins(
        plot_counts, grid_edges[:-1], grid_edges[1:], plot_exposure
    )
    # A merged PHAII is not meaningful for per-detector exposure; return a
    # single detector PHAII for compatibility only when exactly one exists.
    phaii = phaiis[0] if len(phaiis) == 1 else None
    return phaii, data_lc


def _build_summed_background(session, data_lc, *, detectors=None):

    """Interpolate and combine fitted backgrounds for light-curve plotting.

    Args:
        session (dict): Shared analysis state containing the fitted background
            result under ``"bkgd_fit"``.
        data_lc: Data light curve whose bin edges define the target time grid.
        detectors: Optional explicit subset; integrate and sum its individual
            fitted backgrounds rather than all background groups.

    Returns:
        BackgroundRates or None: Background rates interpolated onto the data
            light-curve bins, or ``None`` if no background fit is available.

    Raises:
        ValueError: If a fitted background does not cover the full plotted
            light-curve time range.
    """

    bkgd_result = session.get("bkgd_fit")

    if bkgd_result is None:
        return None

    # Use the actual plotted light-curve bin edges as the target grid so the
    # background overlay is aligned exactly with the data being displayed.
    target_tstart = np.asarray(data_lc.lo_edges, dtype=float)
    target_tstop = np.asarray(data_lc.hi_edges, dtype=float)
    target_centroids = 0.5 * (target_tstart + target_tstop)

    def interpolate_background(background):

        """Interpolate a fitted background onto the plotted time-bin centers.

        Args:
            background (BackgroundRates): Energy-integrated fitted background
                defined on its native time grid.

        Returns:
            tuple: Interpolated rates and rate uncertainties evaluated at the
                data light-curve bin centers.

        Raises:
            ValueError: If the fitted background does not span the full target
                light-curve time range.
        """

        source_tstart = np.asarray(background.tstart, dtype=float)
        source_tstop = np.asarray(background.tstop, dtype=float)
        source_centroids = 0.5 * (source_tstart + source_tstop)

        rates = np.asarray(background.rates, dtype=float).reshape(-1)
        rate_unc = np.asarray(
            background.rate_uncertainty,
            dtype=float,
        ).reshape(-1)

        # Interpolate both the fitted rate and its statistical uncertainty onto
        # the exact time-bin centers used by the plotted data light curve.
        interpolated_rates = np.interp(
            target_centroids,
            source_centroids,
            rates,
            left=np.nan,
            right=np.nan,
        )
        interpolated_unc = np.interp(
            target_centroids,
            source_centroids,
            rate_unc,
            left=np.nan,
            right=np.nan,
        )

        if not (
            np.isfinite(interpolated_rates).all()
            and np.isfinite(interpolated_unc).all()
        ):
            raise ValueError(
                "Background model does not cover the full "
                "data light-curve time range."
            )

        return interpolated_rates, interpolated_unc

    if detectors is None:
        backgrounds = [group.integrated_background
                       for group in bkgd_result.groups.values()]
    else:
        backgrounds = []
        for det in detectors:
            name = det.spec.name.lower()
            if name not in bkgd_result.detector_backgrounds:
                raise ValueError(f"Missing fitted background for {name}")
            backgrounds.append(bkgd_result.detector_backgrounds[name].integrate_energy(
                *det.spec.energy_range
            ))
    if not backgrounds:
        raise ValueError("No fitted backgrounds are available")
    group_rates, group_uncertainties = zip(*[
        interpolate_background(background) for background in backgrounds
    ])
    rates = np.sum(group_rates, axis=0)
    rate_unc = np.sqrt(np.sum(np.square(group_uncertainties), axis=0))

    # The background has already been integrated over energy, so retain a
    # single placeholder energy channel while preserving the plotted time grid.
    return BackgroundRates(
        rates[:, None],
        rate_unc[:, None],
        target_tstart,
        target_tstop,
        np.array([0.0]),
        np.array([1.0]),
        exposure=np.asarray(data_lc.exposure, dtype=float),
    )


def _summed_bb_plot_rates(bb_result, detectors):
    """Display-only sum of per-detector rates on the existing BB edges.

    Native BB rates are total counts / summed detector exposure. The plotted
    light curve uses sum(counts_i / exposure_i), with energy-selected TTE
    exposure as in the verified post-hoc plotting correction. Do not change
    the BB result, edges, counts, or timing analysis. Multiplying by the
    number of detectors is not exact when exposures differ.
    """
    if bb_result is None:
        raise ValueError("bb_result is required for plotting Bayesian Blocks.")
    edges = np.asarray(bb_result.edges, dtype=float)
    if (edges.ndim != 1 or edges.size < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("Invalid BB edges for plotting")
    if len(bb_result.rates) != edges.size - 1:
        raise ValueError("BB rate and edge counts disagree")
    if not detectors:
        raise ValueError("No timing detectors available for BB overlay")

    summed_rates = np.zeros(edges.size - 1, dtype=float)
    for det in detectors:
        events = np.asarray(det.source_tte.data.times, dtype=float)
        counts = np.histogram(events, bins=edges)[0]
        phaii = det.source_tte.to_phaii(bin_by_edges, edges)
        exposure = np.asarray(phaii.data.exposure, dtype=float)
        lo = np.asarray(phaii.data.tstart, dtype=float)
        hi = np.asarray(phaii.data.tstop, dtype=float)
        if (exposure.shape != counts.shape or lo.shape != counts.shape
                or hi.shape != counts.shape or not np.isfinite(exposure).all()
                or np.any(exposure <= 0)
                or np.any(exposure > np.diff(edges) + 1e-8)
                or not np.allclose(lo, edges[:-1], atol=1e-9, rtol=0)
                or not np.allclose(hi, edges[1:], atol=1e-9, rtol=0)):
            raise ValueError(f"Invalid per-block exposure/grid for {det.spec.name}")
        summed_rates += counts / exposure
    if not np.isfinite(summed_rates).all():
        raise ValueError("Invalid summed BB overlay rates")
    return summed_rates


def _plot_bayesian_blocks(bb_result, detectors):
    """Overlay summed timing-detector rates without modifying BB products."""
    rates = _summed_bb_plot_rates(bb_result, detectors)
    edges = bb_result.edges
    plt.step(
        edges,
        np.r_[rates, rates[-1]],
        where='post',
        linewidth=2,
        label='Bayesian Blocks (summed detectors)',
    )
    plt.xlim(edges[0], edges[-1])


def run(session, mode: str, bin_rate: Optional[float] = None, time_ref: float = 0.0) -> LightcurvePlotResult:

    """Generate and save a diagnostic light-curve figure.

    Args:
        session (dict): Shared analysis state containing preprocessing,
            background-fit, and optionally Bayesian-Blocks results.
        mode (str): Plot type. Must be ``"with_background"``,
            ``"without_background"``, or ``"with_background_and_bb"``.
            BB-overlay mode uses only timing detectors for data, background,
            and summed per-detector BB rates. Other modes use all prepared
            detectors. Native BB rates and scientific products are unchanged.
        bin_rate (float, optional): Light-curve bin width in seconds. If not
            provided, the Bayesian-Blocks binning interval is used.
        time_ref (float, optional): Bin alignment reference in trigger-relative
            seconds. Default is 0.0.

    Returns:
        (:class:`~mural.lightcurve_plot.LightcurvePlotResult`): Generated
            light-curve products and plotting
            metadata.

    Raises:
        ValueError: If required session products are missing or an unsupported
            plotting mode is requested.
    """

    prep = session.get("prep")
    if prep is None:
        raise ValueError("session['prep'] is required for lightcurve plotting.")

    bb_result = session.get("bb_result")

    # When no plotting bin width is supplied, reuse the Bayesian-Blocks
    # analysis bin width so the diagnostic light curve is generated at the
    # same base time resolution used for the timing analysis.
    if bin_rate is None:
        if bb_result is None:
            raise ValueError("Either provide bin_rate or populate session['bb_result'].")
        bin_rate = bb_result.dt

    # BB is defined only for timing detectors. In this mode all three plotted
    # products must refer to that same set (e.g. NaI without optional BGO).
    detectors = (list(prep.timing_detectors)
                 if mode == "with_background_and_bb" else None)
    phaii, data_lc = _build_data_lightcurve(
        session, bin_rate=bin_rate, time_ref=time_ref, detectors=detectors
    )

    lc_bkgd = None
    lcplots = None

    # Build only the overlays requested by the selected diagnostic mode; the
    # fitted background itself is not modified by any of these plotting paths.
    if mode == "with_background":
        lc_bkgd = _build_summed_background(session, data_lc)
        if lc_bkgd is None:
            raise ValueError("session['bkgd_fit'] is required for plotting with background.")
        lcplots = Lightcurve(data=data_lc, background=lc_bkgd)
        lcplots.background._artists[0].set_label("Background")
        plt.legend()

    elif mode == "without_background":
        lcplots = Lightcurve(data=data_lc)

    elif mode == "with_background_and_bb":
        lc_bkgd = _build_summed_background(session, data_lc, detectors=detectors)
        if lc_bkgd is None:
            raise ValueError("session['bkgd_fit'] is required for plotting with background and Bayesian Blocks.")
        lcplots = Lightcurve(data=data_lc, background=lc_bkgd)
        lcplots.background._artists[0].set_label("Background")
        _plot_bayesian_blocks(bb_result, detectors)
        plt.ylabel(r"Summed timing-detector count rate (counts s$^{-1}$)")
        plt.legend()

    else:
        raise ValueError(
            "mode must be one of: 'with_background', 'without_background', 'with_background_and_bb'"
        )
    burst_root = burst_output_dir_from_data_dir(prep.config.burst_dir)
    burst_name = burst_root.name
    outdir = burst_root / "lightcurve_plots"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / f"{burst_name}_{mode}.png"

    fig = plt.gcf()
    fig.tight_layout()
    fig.savefig(outfile, dpi=300)
    plt.close(fig)

    print(f"Saved light curve plot: {outfile}")

    return LightcurvePlotResult(
        phaii=phaii,
        data_lc=data_lc,
        lc_bkgd=lc_bkgd,
        plotter=lcplots,
        mode=mode,
    )