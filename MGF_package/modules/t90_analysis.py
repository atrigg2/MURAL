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


def robust_txx(
    bin_edges,
    total_counts,
    count_errors,
    frac_lo,
    frac_hi
):
    """
    Robust BAT-style duration and uncertainty.
    Guaranteed to never return NaNs.
    """
    bin_edges = np.asarray(bin_edges, dtype=float)
    total_counts = np.asarray(total_counts, dtype=float)
    count_errors = np.asarray(count_errors, dtype=float)

    cum_tot = np.cumsum(total_counts)
    total = cum_tot[-1]

    if total <= 0:
        width = bin_edges[-1] - bin_edges[0]
        return 0.0, width

    f = cum_tot / total

    def find_crossing(fvals, edges, level):
        idx = np.searchsorted(fvals, level)
        idx = np.clip(idx, 1, len(fvals) - 1)

        f0, f1 = fvals[idx - 1], fvals[idx]
        t0, t1 = edges[idx], edges[idx + 1]

        if f1 == f0:
            return 0.5 * (t0 + t1)

        return t0 + (level - f0) * (t1 - t0) / (f1 - f0)

    t_lo = find_crossing(f, bin_edges, frac_lo)
    t_hi = find_crossing(f, bin_edges, frac_hi)
    duration = max(t_hi - t_lo, 0.0)

    FRMS = np.sqrt(np.sum((count_errors / total) ** 2))
    f_upper = np.clip(f + FRMS, 0.0, 1.0)
    f_lower = np.clip(f - FRMS, 0.0, 1.0)

    t_lo_u = find_crossing(f_upper, bin_edges, frac_lo)
    t_lo_l = find_crossing(f_lower, bin_edges, frac_lo)
    t_hi_u = find_crossing(f_upper, bin_edges, frac_hi)
    t_hi_l = find_crossing(f_lower, bin_edges, frac_hi)

    e_lo = abs(t_lo_u - t_lo_l) / 2.0
    e_hi = abs(t_hi_u - t_hi_l) / 2.0
    duration_err = np.sqrt(e_lo ** 2 + e_hi ** 2)

    if not np.isfinite(duration_err):
        duration_err = bin_edges[-1] - bin_edges[0]

    return duration, duration_err


def _crossing_time(fvals, edges, level):
    idx = np.searchsorted(fvals, level)
    idx = np.clip(idx, 1, len(fvals) - 1)

    f0, f1 = fvals[idx - 1], fvals[idx]
    t0, t1 = edges[idx - 1], edges[idx]

    if f1 == f0:
        return 0.5 * (t0 + t1)

    return t0 + (level - f0) * (t1 - t0) / (f1 - f0)


def _mode_config(mode: str) -> Dict[str, float]:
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
    phaii = tte_merge.to_phaii(bin_by_time, bb_result.dt, time_ref=0.0)
    edges = np.asarray(bb_result.edges, dtype=float)

    if len(edges) < 4:
        raise RuntimeError("Insufficient Bayesian blocks for duration analysis")

    burst_tstart = edges[1]
    burst_tstop = edges[-2]

    bb_counts = []
    bb_widths = []

    for i in range(len(edges) - 1):
        lc = phaii.to_lightcurve(time_range=(edges[i], edges[i + 1]))
        bb_counts.append(np.sum(lc.counts))
        bb_widths.append(np.sum(lc.exposure))

    bb_counts = np.asarray(bb_counts, dtype=float)
    bb_widths = np.asarray(bb_widths, dtype=float)

    if np.any(bb_widths <= 0):
        raise RuntimeError("One or more Bayesian Block bins have non-positive exposure.")

    bkg_rate_1 = bb_counts[0] / bb_widths[0]
    bkg_rate_2 = bb_counts[-1] / bb_widths[-1]

    bb_centers = 0.5 * (edges[:-1] + edges[1:])
    bkg_rates = np.interp(
        bb_centers,
        [bb_centers[0], bb_centers[-1]],
        [bkg_rate_1, bkg_rate_2]
    )

    bkg_counts = bkg_rates * bb_widths

    # Preserve your current behavior:
    total_counts = bb_counts
    count_errors = np.sqrt(bb_counts + bkg_counts)

    mask = (edges[:-1] >= burst_tstart) & (edges[1:] <= burst_tstop)
    selected_idx = np.where(mask)[0]

    if len(selected_idx) == 0:
        raise RuntimeError("No Bayesian Blocks selected inside burst interval.")

    selected_edges = edges[selected_idx[0]: selected_idx[-1] + 2]
    selected_counts = total_counts[mask]
    selected_errors = count_errors[mask]

    if mode == "t100":
        duration = float(burst_tstop - burst_tstart)
        duration_err = 0.0
    else:
        duration, duration_err = robust_txx(
            selected_edges,
            selected_counts,
            selected_errors,
            frac_lo,
            frac_hi,
        )

    cum_counts = np.cumsum(selected_counts)

    cum_counts = np.cumsum(selected_counts)
    total = cum_counts[-1]

    if total <= 0:
        raise RuntimeError("Selected burst interval has non-positive total counts.")

    cdf = cum_counts / total
    cdf_edges = np.concatenate([[0.0], cdf])

    FRMS = np.sqrt(np.sum((selected_errors / total) ** 2))
    cdf_upper = np.clip(cdf_edges + FRMS, 0.0, 1.0)
    cdf_lower = np.clip(cdf_edges - FRMS, 0.0, 1.0)

    if mode == "t100":
        t_lo = float(burst_tstart)
        t_hi = float(burst_tstop)

        t_lo_u = t_lo
        t_lo_l = t_lo
        t_hi_u = t_hi
        t_hi_l = t_hi

        t_lo_err = 0.0
        t_hi_err = 0.0
    else:
        t_lo = _crossing_time(cdf_edges, selected_edges, frac_lo)
        t_hi = _crossing_time(cdf_edges, selected_edges, frac_hi)

        t_lo_u = _crossing_time(cdf_upper, selected_edges, frac_lo)
        t_lo_l = _crossing_time(cdf_lower, selected_edges, frac_lo)
        t_hi_u = _crossing_time(cdf_upper, selected_edges, frac_hi)
        t_hi_l = _crossing_time(cdf_lower, selected_edges, frac_hi)

        t_lo_err = abs(t_lo_u - t_lo_l) / 2.0
        t_hi_err = abs(t_hi_u - t_hi_l) / 2.0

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