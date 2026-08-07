"""Calculate T50, T90, and T100 durations from fine-bin light curves.

This module uses Bayesian Blocks to define the detected burst interval, then
measures cumulative-count duration quantities from the original fine
light-curve bins within that interval. T50 and T90 are determined from the
25--75% and 5--95% cumulative-count crossings, respectively, while T100 spans
the full selected fine-bin interval.

Statistical duration uncertainties are estimated from upper and lower
cumulative-count curves using the observed Poisson count uncertainties.
"""

from dataclasses import dataclass
from typing import Dict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gdt.core.binning.unbinned import bin_by_time


try:
    from modules.config_loader import (
        load_burst_timing_config,
        save_burst_timing_config,
        burst_timing_config_path,
    )
except ImportError:
    from config_loader import (
        load_burst_timing_config,
        save_burst_timing_config,
        burst_timing_config_path,
    )


@dataclass
class DurationResult:

    """Store duration measurements and cumulative-count diagnostics.

    Attributes:
        mode (str): Duration mode, such as ``"t50"``, ``"t90"``, or ``"t100"``.
        duration (float): Measured duration in seconds.
        duration_err (float): Statistical uncertainty on the duration in seconds.
        frac_lo (float): Lower cumulative-count fraction defining the duration.
        frac_hi (float): Upper cumulative-count fraction defining the duration.
        t_lo (float): Time of the lower cumulative-count crossing in seconds.
        t_hi (float): Time of the upper cumulative-count crossing in seconds.
        t_lo_err (float): Statistical uncertainty on the lower crossing time.
        t_hi_err (float): Statistical uncertainty on the upper crossing time.
        burst_tstart (float): Start of the Bayesian-Block-defined burst interval.
        burst_tstop (float): Stop of the Bayesian-Block-defined burst interval.
        selected_edges: Fine-bin edges used for the duration calculation.
        selected_counts: Observed counts in the selected fine bins.
        selected_errors: Statistical count uncertainties for the selected bins.
        cdf_edges: Cumulative-count fractions evaluated at selected bin edges.
        cdf_upper: Upper statistical cumulative-fraction curve.
        cdf_lower: Lower statistical cumulative-fraction curve.
    """

    mode: str
    duration: float
    duration_err: float
    frac_lo: float
    frac_hi: float
    t_lo: float
    t_hi: float
    t_lo_err: float
    t_hi_err: float
    burst_tstart: float
    burst_tstop: float
    selected_edges: np.ndarray
    selected_counts: np.ndarray
    selected_errors: np.ndarray
    cdf_edges: np.ndarray
    cdf_upper: np.ndarray
    cdf_lower: np.ndarray


def _crossing_time(fvals, edges, level):

    """Interpolate the time at which a cumulative fraction reaches a level.

    Args:
        fvals: Monotonic cumulative-fraction values evaluated at bin edges.
        edges: Time-bin edges corresponding to the cumulative fractions.
        level (float): Target cumulative fraction.

    Returns:
        float: Interpolated crossing time in seconds.
    """

    idx = np.searchsorted(fvals, level)
    idx = np.clip(idx, 1, len(fvals) - 1)

    f0, f1 = fvals[idx - 1], fvals[idx]
    t0, t1 = edges[idx - 1], edges[idx]

    if f1 == f0:
        return 0.5 * (t0 + t1)

    return t0 + (level - f0) * (t1 - t0) / (f1 - f0)


def _mode_config(mode: str) -> Dict[str, float]:

    """Return the cumulative-fraction definition for a duration mode.

    Args:
        mode (str): Duration mode, one of ``"t50"``, ``"t90"``, or ``"t100"``.

    Returns:
        dict: Lower and upper cumulative fractions and a display label.

    Raises:
        ValueError: If the requested duration mode is unsupported.
    """

    mode = mode.lower()

    if mode == "t50":
        return {"frac_lo": 0.25, "frac_hi": 0.75, "label": "T50"}
    elif mode == "t90":
        return {"frac_lo": 0.05, "frac_hi": 0.95, "label": "T90"}
    elif mode == "t100":
        return {"frac_lo": 0.00, "frac_hi": 1.00, "label": "T100"}
    else:
        raise ValueError("mode must be one of: 't50', 't90', 't100'")


def _plot_duration_cdf(
    selected_edges,
    cdf_edges,
    cdf_upper,
    cdf_lower,
    frac_lo,
    frac_hi,
    t_lo,
    t_hi,
    t_lo_l,
    t_lo_u,
    t_hi_l,
    t_hi_u,
    duration_label,
    duration,
    duration_err,
    burst_dir=None,
    mode=None,
):

    """Plot the cumulative-count duration measurement and uncertainty.

    Args:
        selected_edges: Fine-bin time edges used for the duration analysis.
        cdf_edges: Cumulative-count fractions at the selected bin edges.
        cdf_upper: Upper statistical cumulative-fraction curve.
        cdf_lower: Lower statistical cumulative-fraction curve.
        frac_lo (float): Lower cumulative fraction defining the duration.
        frac_hi (float): Upper cumulative fraction defining the duration.
        t_lo (float): Lower duration crossing time in seconds.
        t_hi (float): Upper duration crossing time in seconds.
        t_lo_l (float): Lower bound on the lower crossing time.
        t_lo_u (float): Upper bound on the lower crossing time.
        t_hi_l (float): Lower bound on the upper crossing time.
        t_hi_u (float): Upper bound on the upper crossing time.
        duration_label (str): Display label such as ``"T50"`` or ``"T90"``.
        duration (float): Measured duration in seconds.
        duration_err (float): Statistical duration uncertainty in seconds.
        burst_dir (str or pathlib.Path, optional): Burst-data directory used
            to determine the plot output location.
        mode (str, optional): Duration mode used in the output filename.
    """

    plt.figure(figsize=(5, 5))

    plt.step(selected_edges, cdf_edges, where="post", color="k", lw=2, label="CDF")

    plt.fill_between(
        selected_edges,
        cdf_lower,
        cdf_upper,
        step="post",
        color="gray",
        alpha=0.35,
        label="±1σ (FRMS)"
    )

    plt.axhline(frac_lo, color="C0", ls="--", alpha=0.6)
    plt.axhline(frac_hi, color="C1", ls="--", alpha=0.6)

    plt.axvline(t_lo, color="C0", ls="--", label=f"{int(frac_lo * 100)}% crossing")
    plt.axvline(t_hi, color="C1", ls="--", label=f"{int(frac_hi * 100)}% crossing")

    plt.axvspan(t_lo_l, t_lo_u, color="C0", alpha=0.15)
    plt.axvspan(t_hi_l, t_hi_u, color="C1", alpha=0.15)

    plt.plot([], [], " ", label=f"{duration_label} = {duration:.6f} ± {duration_err:.6f} s")

    plt.xlabel("Time (s)")
    plt.ylabel("Cumulative Fraction")
    plt.ylim(0.0, 1.02)
    plt.xlim(selected_edges[0], selected_edges[-1])
    plt.legend()
    plt.title(f"{duration_label} CDF")

    fig = plt.gcf()
    fig.tight_layout()

    if burst_dir is not None and mode is not None:
        burst_dir = Path(burst_dir)
        burst_name = burst_dir.parent.name

        outdir = burst_dir.parent / "duration_plots"
        outdir.mkdir(parents=True, exist_ok=True)

        outfile = outdir / f"{burst_name}_{mode}.png"
        fig.savefig(outfile, dpi=300)
        print(f"Saved duration plot: {outfile}")
    else:
        print("No burst_dir/mode supplied; duration plot was not saved.")

    plt.close(fig)


def _save_duration_timing_config(session, result):

    """Save a duration result to the burst timing configuration.

    Args:
        session (dict): Shared analysis state containing the preprocessing
            result and burst-data location.
        result (DurationResult): Completed duration measurement to persist.
    """

    prep = session["prep"]
    burst_dir = prep.config.burst_dir

    timing_config = load_burst_timing_config(burst_dir)

    if timing_config is None:
        timing_config = {}

    timing_config["duration"] = timing_config.get("duration", {})

    timing_config["duration"][result.mode] = {
        "duration": float(result.duration),
        "duration_err": float(result.duration_err),
        "frac_lo": float(result.frac_lo),
        "frac_hi": float(result.frac_hi),
        "t_lo": float(result.t_lo),
        "t_hi": float(result.t_hi),
        "t_lo_err": float(result.t_lo_err),
        "t_hi_err": float(result.t_hi_err),
        "burst_tstart": float(result.burst_tstart),
        "burst_tstop": float(result.burst_tstop),
        "selected_edges": [
            round(float(x), 6)
            for x in result.selected_edges
        ],
        "selected_counts": [
            float(x)
            for x in result.selected_counts
        ],
        "selected_errors": [
            float(x)
            for x in result.selected_errors
        ],
    }

    save_burst_timing_config(burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(burst_dir)}")


def run(session, mode: str = "t90") -> DurationResult:

    """Calculate a T50, T90, or T100 burst duration.

    Bayesian Blocks define the detected burst interval, while the duration
    measurement itself uses the original fine light-curve bins within that
    interval.

    Args:
        session (dict): Shared analysis state containing preprocessing and
            Bayesian-Blocks results.
        mode (str): Duration mode, one of ``"t50"``, ``"t90"``, or ``"t100"``.

    Returns:
        DurationResult: Duration measurement, statistical uncertainty,
            cumulative-count diagnostics, and selected fine-bin data.

    Raises:
        ValueError: If required session products are missing or the requested
            duration mode is unsupported.
        RuntimeError: If the Bayesian-Block interval is insufficient, no valid
            fine bins are selected, or the selected counts are non-positive.
    """

    prep = session["prep"]
    bb_result = session["bb_result"]

    if prep is None:
        raise ValueError("session['prep'] is required for duration analysis.")
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for duration analysis.")

    mode = mode.lower()
    mode_cfg = _mode_config(mode)
    frac_lo = mode_cfg["frac_lo"]
    frac_hi = mode_cfg["frac_hi"]
    duration_label = mode_cfg["label"]

    tte_merge = prep.merged_tte

    # Rebin the merged TTE events at the same fine base resolution used by the
    # Bayesian-Blocks analysis; the block edges define the interval, not the
    # time resolution of the cumulative duration measurement.
    phaii = tte_merge.to_phaii(bin_by_time, bb_result.dt, time_ref=0.0)
    edges = np.asarray(bb_result.edges, dtype=float)

    if len(edges) < 4:
        raise RuntimeError("Insufficient Bayesian blocks for duration analysis")

    # Treat the first and last Bayesian Blocks as background-dominated,
    # so the interior block edges define the detected burst interval.
    burst_tstart = edges[1]
    burst_tstop = edges[-2]

    # Exclude the first and last Bayesian Blocks when defining the detected
    # burst interval, following the adopted battblocks-style interval convention.
    fine_lc = phaii.to_lightcurve(
        time_range=(burst_tstart, burst_tstop)
    )

    fine_lo = np.asarray(fine_lc.lo_edges, dtype=float)
    fine_hi = np.asarray(fine_lc.hi_edges, dtype=float)
    fine_counts = np.asarray(
        fine_lc.counts,
        dtype=float,
    ).reshape(-1)
    fine_exposure = np.asarray(
        fine_lc.exposure,
        dtype=float,
    ).reshape(-1)

    # Restrict the duration calculation to complete, positive-exposure fine bins
    # that lie wholly inside the Bayesian-Block-defined burst interval.
    fine_mask = (
        (fine_lo >= burst_tstart)
        & (fine_hi <= burst_tstop)
        & (fine_exposure > 0)
    )

    if not np.any(fine_mask):
        raise RuntimeError(
            "No fine light-curve bins selected inside "
            "the burst interval."
        )

    selected_lo = fine_lo[fine_mask]
    selected_hi = fine_hi[fine_mask]
    selected_counts = fine_counts[fine_mask]

    # Reconstruct a contiguous edge array from the selected fine-bin lower
    # boundary followed by each selected bin's upper boundary.
    selected_edges = np.concatenate(
        ([selected_lo[0]], selected_hi)
    )

    # For battblocks-style bkgsub=NO Poisson data, the observed counts already
    # include source and background, so their uncertainty is sqrt(counts).
    selected_errors = np.sqrt(
        np.clip(
            selected_counts,
            0.0,
            None,
        )
    )

    cum_counts = np.cumsum(selected_counts)
    total = cum_counts[-1]

    if total <= 0:
        raise RuntimeError("Selected burst interval has non-positive total counts.")

    cdf = cum_counts / total
    cdf_edges = np.concatenate([[0.0], cdf])

    # Construct upper and lower cumulative-fraction curves using the combined
    # fractional RMS count uncertainty across the selected fine bins.
    FRMS = np.sqrt(np.sum((selected_errors / total) ** 2))
    cdf_upper = np.clip(cdf_edges + FRMS, 0.0, 1.0)
    cdf_lower = np.clip(cdf_edges - FRMS, 0.0, 1.0)

    if mode == "t100":

        # T100 spans the full set of fine bins selected inside the
        # Bayesian-Block-defined burst interval.
        t_lo = float(selected_edges[0])
        t_hi = float(selected_edges[-1])

        # T100 is defined by the full selected fine-bin interval rather than
        # fractional-count crossings, so no crossing-time uncertainty is assigned.
        t_lo_u = t_lo
        t_lo_l = t_lo
        t_hi_u = t_hi
        t_hi_l = t_hi

        t_lo_err = 0.0
        t_hi_err = 0.0
    else:
        t_lo = _crossing_time(cdf_edges, selected_edges, frac_lo)
        t_hi = _crossing_time(cdf_edges, selected_edges, frac_hi)

        # Estimate each crossing-time uncertainty from half the separation
        # between the upper- and lower-CDF crossing times.
        t_lo_u = _crossing_time(cdf_upper, selected_edges, frac_lo)
        t_lo_l = _crossing_time(cdf_lower, selected_edges, frac_lo)
        t_hi_u = _crossing_time(cdf_upper, selected_edges, frac_hi)
        t_hi_l = _crossing_time(cdf_lower, selected_edges, frac_hi)

        t_lo_err = abs(t_lo_u - t_lo_l) / 2.0
        t_hi_err = abs(t_hi_u - t_hi_l) / 2.0

    # Combine the independent lower- and upper-crossing uncertainties in
    # quadrature to obtain the statistical uncertainty on the duration.
    duration = max(t_hi - t_lo, 0.0)
    duration_err = np.sqrt(
        t_lo_err ** 2 + t_hi_err ** 2
    )

    print(f"{duration_label} = {duration:.6f} ± {duration_err:.6f} s")

    _plot_duration_cdf(
        selected_edges,
        cdf_edges,
        cdf_upper,
        cdf_lower,
        frac_lo,
        frac_hi,
        t_lo,
        t_hi,
        t_lo_l,
        t_lo_u,
        t_hi_l,
        t_hi_u,
        duration_label,
        duration,
        duration_err,
        burst_dir=prep.config.burst_dir,
        mode=mode,
    )

    result = DurationResult(
        mode=mode,
        duration=duration,
        duration_err=duration_err,
        frac_lo=frac_lo,
        frac_hi=frac_hi,
        t_lo=t_lo,
        t_hi=t_hi,
        t_lo_err=t_lo_err,
        t_hi_err=t_hi_err,
        burst_tstart=burst_tstart,
        burst_tstop=burst_tstop,
        selected_edges=selected_edges,
        selected_counts=selected_counts,
        selected_errors=selected_errors,
        cdf_edges=cdf_edges,
        cdf_upper=cdf_upper,
        cdf_lower=cdf_lower,
    )

    _save_duration_timing_config(session, result)

    return result