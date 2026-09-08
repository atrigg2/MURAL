"""Create light-curve products for transient timing analysis.

This module builds binned light curves from the merged TTE event data and
optionally overlays fitted background models and Bayesian-Block rates. Fitted
backgrounds are interpolated onto the plotted light-curve time grid before
being passed to the GDT plotting interface.

The plotting operations in this module are diagnostic only and do not modify
the fitted background models or downstream timing and spectral results.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, List

import matplotlib.pyplot as plt
import numpy as np

from gdt.core.background.fitter import BackgroundRates
from gdt.core.binning.unbinned import bin_by_time
from gdt.core.plot.lightcurve import Lightcurve


@dataclass
class LightcurvePlotResult:

    """Store the products created by the light-curve plotting workflow.

    Attributes:
        phaii: Binned PHAII data created from the merged TTE events.
        data_lc: Data light curve derived from the PHAII object.
        lc_bkgd: Background light curve used for plotting, if requested.
        plotter: GDT light-curve plotting object.
        mode (str): Plotting mode used for the generated figure.
    """

    phaii: Any
    data_lc: Any
    lc_bkgd: BackgroundRates
    plotter: Any
    mode: str


def _build_data_lightcurve(session, bin_rate: float, time_ref: float = 0.0):

    """Build a binned light curve from the merged TTE event data.

    Args:
        session (dict): Shared analysis state containing the preprocessing
            result under ``"prep"``.
        bin_rate (float): Light-curve bin width in seconds.
        time_ref (float): Reference time used to align the bin edges.

    Returns:
        tuple: The binned PHAII object and its corresponding light curve.
    """

    prep = session["prep"]
    tte_merge = prep.merged_tte

    phaii = tte_merge.to_phaii(bin_by_time, bin_rate, time_ref=time_ref)
    data_lc = phaii.to_lightcurve()
    return phaii, data_lc


def _build_summed_background(session, data_lc):

    """Interpolate and combine fitted backgrounds for light-curve plotting.

    Args:
        session (dict): Shared analysis state containing the fitted background
            result under ``"bkgd_fit"``.
        data_lc: Data light curve whose bin edges define the target time grid.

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

        rates = np.asarray(background.rates, dtype=float).squeeze()
        rate_unc = np.asarray(
            background.rate_uncertainty,
            dtype=float,
        ).squeeze()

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

    nai_rates, nai_unc = interpolate_background(
        bkgd_result.nai.integrated_background
    )

    rates = nai_rates
    rate_unc = nai_unc

    # When a BGO background is available, combine the detector-group rates
    # and add their independent statistical uncertainties in quadrature.
    if bkgd_result.bgo is not None:
        bgo_rates, bgo_unc = interpolate_background(
            bkgd_result.bgo.integrated_background
        )

        rates = nai_rates + bgo_rates
        rate_unc = np.sqrt(nai_unc**2 + bgo_unc**2)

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


def _plot_bayesian_blocks(bb_result):

    """Overlay Bayesian-Block rates on the current light-curve figure.

    Args:
        bb_result: Bayesian-Blocks result containing block edges and rates.

    Raises:
        ValueError: If no Bayesian-Blocks result is provided.
    """

    if bb_result is None:
        raise ValueError("bb_result is required for plotting Bayesian Blocks.")
    
    edges = bb_result.edges
    rates = bb_result.rates

    if not rates:
        print('No Bayesian blocks bins were produced (rates empty).')
        return
    
    # Repeat the final block rate so the rate array matches the number of block
    # edges required for a post-style step plot.
    plt.step(
        edges,
        rates + [rates[-1]],
        where='post',
        linewidth=2,
        label='Bayesian Blocks',
    )
    plt.xlim(edges[0], edges[-1])


def run(session, mode: str, bin_rate: Optional[float] = None, time_ref: float = 0.0) -> LightcurvePlotResult:

    """Generate and save a diagnostic light-curve figure.

    Args:
        session (dict): Shared analysis state containing preprocessing,
            background-fit, and optionally Bayesian-Blocks results.
        mode (str): Plot type. Must be ``"with_background"``,
            ``"without_background"``, or ``"with_background_and_bb"``.
        bin_rate (float, optional): Light-curve bin width in seconds. If not
            provided, the Bayesian-Blocks binning interval is used.
        time_ref (float): Reference time used to align the light-curve bins.

    Returns:
        LightcurvePlotResult: Generated light-curve products and plotting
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

    phaii, data_lc = _build_data_lightcurve(session, bin_rate=bin_rate, time_ref=time_ref)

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
        lc_bkgd = _build_summed_background(session, data_lc)
        if lc_bkgd is None:
            raise ValueError("session['bkgd_fit'] is required for plotting with background and Bayesian Blocks.")
        lcplots = Lightcurve(data=data_lc, background=lc_bkgd)
        lcplots.background._artists[0].set_label("Background")
        _plot_bayesian_blocks(bb_result)
        plt.legend()

    else:
        raise ValueError(
            "mode must be one of: 'with_background', 'without_background', 'with_background_and_bb'"
        )
    burst_name = Path(prep.config.burst_dir).parent.name
    outdir = Path(prep.config.burst_dir).parent / "lightcurve_plots"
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