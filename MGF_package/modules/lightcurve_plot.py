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
    phaii: Any
    data_lc: Any
    lc_bkgd: BackgroundRates
    plotter: Any
    mode: str


def _build_data_lightcurve(session, bin_rate: float, time_ref: float = 0.0):
    prep = session["prep"]
    tte_merge = prep.merged_tte

    phaii = tte_merge.to_phaii(bin_by_time, bin_rate, time_ref=time_ref)
    data_lc = phaii.to_lightcurve()
    return phaii, data_lc

def _build_summed_background(session):
    bkgd_result = session.get("bkgd_fit")
    if bkgd_result is None:
        return None

    nai_lc_bkgd = bkgd_result.nai.integrated_background

    if bkgd_result.bgo is None:
        return nai_lc_bkgd

    bgo_lc_bkgd = bkgd_result.bgo.integrated_background

    # temporary safety checks
    if len(nai_lc_bkgd.tstart) != len(bgo_lc_bkgd.tstart):
        raise ValueError("NaI and BGO background light curves have different numbers of bins.")

    if not (
        (nai_lc_bkgd.tstart == bgo_lc_bkgd.tstart).all() and
        (nai_lc_bkgd.tstop == bgo_lc_bkgd.tstop).all()
    ):
        raise ValueError("NaI and BGO background light curves are not time-aligned.")

    # build a single-channel BackgroundRates object for plotting
    rates = nai_lc_bkgd.rates + bgo_lc_bkgd.rates
    rate_unc = np.sqrt(
        nai_lc_bkgd.rate_uncertainty**2 + bgo_lc_bkgd.rate_uncertainty**2
    )

    return BackgroundRates(
        rates[:, None],
        rate_unc[:, None],
        nai_lc_bkgd.tstart,
        nai_lc_bkgd.tstop,
        np.array([0.0]),
        np.array([1.0]),
        exposure=nai_lc_bkgd.exposure,
    )
def _plot_bayesian_blocks(bb_result):
    if bb_result is None:
        raise ValueError("bb_result is required for plotting Bayesian Blocks.")
    
    edges = bb_result.edges
    rates = bb_result.rates

    if not rates:
        print('No Bayesian blocks bins were produced (rates empty).')
        return
    
    plt.step(
        edges,
        rates + [rates[-1]],
        where='post',
        linewidth=2,
        label='Bayesian Blocks',
    )
    plt.xlim(edges[0], edges[-1])


def run(session, mode: str, bin_rate: Optional[float] = None, time_ref: float = 0.0) -> LightcurvePlotResult:
    prep = session.get("prep")
    if prep is None:
        raise ValueError("session['prep'] is required for lightcurve plotting.")

    bb_result = session.get("bb_result")

    if bin_rate is None:
        if bb_result is None:
            raise ValueError("Either provide bin_rate or populate session['bb_result'].")
        bin_rate = bb_result.dt

    phaii, data_lc = _build_data_lightcurve(session, bin_rate=bin_rate, time_ref=time_ref)

    lc_bkgd = None
    lcplots = None

    if mode == "with_background":
        lc_bkgd = _build_summed_background(session)
        if lc_bkgd is None:
            raise ValueError("session['bkgd_fit'] is required for plotting with background.")
        lcplots = Lightcurve(data=data_lc, background=lc_bkgd)
        lcplots.background._artists[0].set_label("Background")
        plt.legend()

    elif mode == "without_background":
        lcplots = Lightcurve(data=data_lc)

    elif mode == "with_background_and_bb":
        lc_bkgd = _build_summed_background(session)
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