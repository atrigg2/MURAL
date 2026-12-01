"""Calculate T50, T90, and T100 durations from fine-bin light curves.

This module uses Bayesian Blocks to define the detected burst interval, then
measures cumulative-count duration quantities from the original fine
light-curve bins within that interval. T50 and T90 are determined from the
25--75% and 5--95% cumulative-count crossings, respectively, while T100 spans the
exact interior Bayesian-Blocks interval.

T50 and T90 share an anchored isotonic CDF of detector-resolved signed net
counts; T100 is the exact interior Bayesian-Blocks interval. T50/T90 report
fast, approximate counting-only FRMS uncertainties conditional on the fitted
background and fixed Bayesian-Blocks interval. These errors are not calibrated
and do not include background-fit, BB-boundary, or isotonic-projection uncertainty.
"""

from dataclasses import dataclass, field
from typing import Dict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gdt.core.binning.unbinned import bin_by_time

from .config_loader import (
    load_burst_timing_config,
    save_burst_timing_config,
    burst_timing_config_path,
    burst_output_dir_from_data_dir,
)


@dataclass
class DurationResult:

    """Store duration measurements and cumulative-count diagnostics.

    Attributes:
        mode (str): Duration mode, such as ``"t50"``, ``"t90"``, or ``"t100"``.
        duration (float): Measured duration in seconds.
        duration_err (float): Approximate counting-only FRMS duration error
            in seconds; NaN if censored or unavailable, including for T100.
        frac_lo (float): Lower cumulative-count fraction defining the duration.
        frac_hi (float): Upper cumulative-count fraction defining the duration.
        t_lo (float): Lower fractional crossing (T50/T90) or interior BB
            start (T100), in trigger-relative seconds.
        t_hi (float): Upper fractional crossing (T50/T90) or interior BB
            stop (T100), in trigger-relative seconds.
        t_lo_err (float): Approximate FRMS lower-crossing error in seconds.
        t_hi_err (float): Approximate FRMS upper-crossing error in seconds.
            Both crossing errors are NaN when unavailable.
        burst_tstart (float): Interior BB start, in trigger-relative seconds.
        burst_tstop (float): Interior BB stop, in trigger-relative seconds.
        selected_edges (np.ndarray): Fine-bin edges in trigger-relative seconds, including
            partial endpoint bins where required.
        selected_counts (np.ndarray): Isotonic-projected net counts for T50/T90; observed
            counts for T100.
        selected_errors (np.ndarray): Square roots of observed counts, not uncertainties
            propagated through background subtraction or isotonic projection.
        cdf_edges (np.ndarray): Cumulative-count fractions evaluated at selected bin edges.
        cdf_upper (np.ndarray): Upper approximate counting-only FRMS curve, or NaNs.
        cdf_lower (np.ndarray): Lower approximate counting-only FRMS curve, or NaNs.
        quality (dict): Estimator, counting-only signal and shape diagnostics,
            BB provenance and uncertainty method/status. Review flags are not
            calibrated detection or acceptance thresholds.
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
    quality: dict = field(default_factory=dict)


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


def _fast_duration_frms_uncertainty(
    cdf_edges, selected_edges, observed_counts, signed_net_total,
    frac_lo, frac_hi,
):
    """Approximate fixed-interval crossing errors using TOTVAR FRMS.

    Apply the counting-only fractional RMS band to the existing anchored
    isotonic, background-subtracted CDF; do not recompute its central crossings.
    For detector-resolved observed Poisson counts, sigma_total=sqrt(sum(Nobs))
    and FRMS=sigma_total / signed_net_total. Background predictions and the BB
    selection are held fixed. This is an inexpensive *approximation*, not a
    calibrated one-sigma interval or propagation through isotonic projection.

    If a shifted CDF would make either fractional crossing fall outside the BB
    interval, mark the uncertainty unavailable rather than extrapolating past
    observed time bins or reporting a misleading zero-length bound.
    """
    cdf = np.asarray(cdf_edges, dtype=float)
    edges = np.asarray(selected_edges, dtype=float)
    observed = np.asarray(observed_counts, dtype=float)
    if (
        observed.ndim != 1 or observed.size == 0
        or edges.shape != (observed.size + 1,)
        or cdf.shape != edges.shape
        or not np.all(np.isfinite(cdf))
        or not np.all(np.isfinite(edges))
        or not np.all(np.isfinite(observed))
        or not np.all(np.diff(edges) > 0)
        or np.any(np.diff(cdf) < -1e-9)
        or np.any(observed < 0)
        or not np.isclose(cdf[0], 0.0, atol=1e-9)
        or not np.isclose(cdf[-1], 1.0, atol=1e-9)
        or not (0.0 < frac_lo < frac_hi < 1.0)
        or not np.isfinite(signed_net_total)
        or signed_net_total <= 0
    ):
        raise ValueError("Invalid CDF, observed counts, or duration fractions")

    frms = float(np.sqrt(np.sum(observed)) / signed_net_total)
    result = {
        "frms": frms,
        "status": "valid",
        "cdf_upper": np.full_like(cdf, np.nan),
        "cdf_lower": np.full_like(cdf, np.nan),
        "t_lo_u": float("nan"),
        "t_lo_l": float("nan"),
        "t_hi_u": float("nan"),
        "t_hi_l": float("nan"),
        "t_lo_err": float("nan"),
        "t_hi_err": float("nan"),
        "duration_err": float("nan"),
    }
    # With an upper CDF shifted above frac_lo at the first edge (or a lower
    # CDF below frac_hi at the final edge), a crossing is censored by the
    # selected BB interval. Do not let _crossing_time extrapolate outside it.
    if not np.isfinite(frms) or frms >= min(frac_lo, 1.0 - frac_hi):
        result["status"] = "censored_at_bb_interval"
        return result

    upper = np.clip(cdf + frms, 0.0, 1.0)
    lower = np.clip(cdf - frms, 0.0, 1.0)
    lo_u = float(_crossing_time(upper, edges, frac_lo))
    lo_l = float(_crossing_time(lower, edges, frac_lo))
    hi_u = float(_crossing_time(upper, edges, frac_hi))
    hi_l = float(_crossing_time(lower, edges, frac_hi))
    lo_err = 0.5 * abs(lo_u - lo_l)
    hi_err = 0.5 * abs(hi_u - hi_l)
    duration_err = float(np.hypot(lo_err, hi_err))
    if not np.isfinite(duration_err):
        result["status"] = "nonfinite_crossing_error"
        return result
    result.update(
        cdf_upper=upper, cdf_lower=lower,
        t_lo_u=lo_u, t_lo_l=lo_l, t_hi_u=hi_u, t_hi_l=hi_l,
        t_lo_err=lo_err, t_hi_err=hi_err, duration_err=duration_err,
    )
    return result


def _background_subtracted_cdf(observed_counts, background_counts):
    """Construct a cumulative distribution from background-subtracted counts.

    Both inputs must contain counts in the same time bins and energy selection.
    Negative net counts are clipped to zero to preserve a monotonic CDF.
    """

    observed = np.asarray(observed_counts, dtype=float).reshape(-1)
    background = np.asarray(background_counts, dtype=float).reshape(-1)

    if observed.shape != background.shape:
        raise ValueError(
            "Observed and background counts must have matching shapes."
        )

    if observed.size == 0:
        raise ValueError("No counts supplied for duration calculation.")

    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(background)):
        raise ValueError("Duration counts must be finite.")

    if np.any(observed < 0) or np.any(background < 0):
        raise ValueError("Observed and background counts must be nonnegative.")

    net_counts = np.maximum(observed - background, 0.0)
    total = float(np.sum(net_counts))

    if total <= 0:
        raise RuntimeError(
            "Background-subtracted burst interval has no positive net counts."
        )

    cdf_edges = np.concatenate(
        ([0.0], np.cumsum(net_counts) / total)
    )

    return net_counts, cdf_edges


def _background_counts_on_bins(
    background, emin, emax, bin_lo, bin_hi, bin_exposure
):
    """Estimate background counts in specified fine time bins.

    Args:
        background (:class:`~gdt.core.background.primitives.BackgroundRates`):
            Detector-specific fitted background.
        emin (float): Lower energy bound in keV.
        emax (float): Upper energy bound in keV.
        bin_lo (np.ndarray): Lower bin edges in trigger-relative seconds.
        bin_hi (np.ndarray): Upper bin edges in trigger-relative seconds.
        bin_exposure (np.ndarray): Effective detector exposure per bin in seconds.

    Returns:
        (np.ndarray): Interpolated background rates multiplied by bin exposure.

    Raises:
        ValueError: If bin dimensions, rates, or exposures are invalid, or if
            fine-bin centers extend outside the background interpolation range.
    """

    integrated = background.integrate_energy(emin, emax)

    model_lo = np.asarray(integrated.tstart, dtype=float)
    model_hi = np.asarray(integrated.tstop, dtype=float)
    model_rates = np.asarray(integrated.rates, dtype=float).reshape(-1)

    bin_lo = np.asarray(bin_lo, dtype=float)
    bin_hi = np.asarray(bin_hi, dtype=float)
    bin_exposure = np.asarray(bin_exposure, dtype=float)

    if (
        bin_lo.ndim != 1
        or bin_hi.shape != bin_lo.shape
        or bin_exposure.shape != bin_lo.shape
        or model_rates.size != model_lo.size
        or model_rates.size != model_hi.size
        or model_rates.size == 0
    ):
        raise ValueError("Invalid background or time-bin dimensions.")

    model_times = 0.5 * (model_lo + model_hi)
    fine_times = 0.5 * (bin_lo + bin_hi)

    if (
        not np.all(np.isfinite(model_times))
        or not np.all(np.isfinite(model_rates))
        or not np.all(np.isfinite(fine_times))
        or not np.all(np.isfinite(bin_exposure))
        or not np.all(bin_hi > bin_lo)
        or not np.all(np.diff(model_times) > 0)
        or np.any(model_rates < 0)
        or np.any(bin_exposure < 0)
    ):
        raise ValueError("Invalid background rates, exposures, or time coordinates.")

    if np.any(fine_times < model_times[0]) or np.any(
        fine_times > model_times[-1]
    ):
        raise ValueError(
            "Fine bins extend beyond background interpolation range."
        )

    fine_rates = np.interp(fine_times, model_times, model_rates)

    return fine_rates * bin_exposure


def _duration_detector_counts(session, selected_edges, with_background=True):
    """Sum timing-detector counts and predicted background on a common grid.

    GDT supplies counts from energy-selected source TTE and exposure from
    each detector's full-energy TTE, retaining deadtime outside the selected
    energy band. Never compute duration exposure from merged detector TTE.

    Args:
        session (dict): Prepared timing streams and, when requested, fitted
            detector backgrounds.
        selected_edges: Strictly increasing trigger-relative time edges in s.
        with_background (bool): Evaluate fitted background counts if True.

    Returns:
        tuple: Observed counts and predicted background counts per time bin;
            the latter is zero when background evaluation is disabled.
    """
    from gdt.core.binning.unbinned import bin_by_edges

    prep = session["prep"]
    cfg = prep.config
    edges = np.asarray(selected_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Duration edges must form a strictly increasing grid")

    timing_detectors = prep.timing_detectors
    if not timing_detectors:
        raise RuntimeError("Duration requires prepared timing detector streams")

    observed = np.zeros(edges.size - 1, dtype=float)
    predicted_background = np.zeros_like(observed)
    models = session["bkgd_fit"].detector_backgrounds if with_background else None

    for prepared in timing_detectors:
        tte = prepared.background_tte
        source_tte = prepared.source_tte
        detector = prepared.spec.name.lower()
        data_detector = tte.detector() if callable(tte.detector) else tte.detector
        if str(data_detector).lower() != detector:
            raise RuntimeError(f"Duration detector identity mismatch: {detector}")
        source_detector = source_tte.detector
        if callable(source_detector):
            source_detector = source_detector()
        if str(source_detector).lower() != detector:
            raise RuntimeError(
                f"NaI source/background detector mismatch: {detector}"
            )

        # This TTE has NOT been sliced in energy. The GDT exposure therefore
        # includes deadtime incurred by photons outside the duration band.
        phaii = tte.to_phaii(bin_by_edges, edges)
        lo = np.asarray(phaii.data.tstart, dtype=float)
        hi = np.asarray(phaii.data.tstop, dtype=float)
        exposure = np.asarray(phaii.data.exposure, dtype=float)
        # Preprocessing selected energy BEFORE time slicing. Retain those
        # independent source TTEs to avoid slice-order differences and
        # merged-stream timestamp deduplication. Keep exposure from the
        # separate full-energy background TTE binned above.
        energy_phaii = source_tte.to_phaii(bin_by_edges, edges)
        energy_lo = np.asarray(energy_phaii.data.tstart, dtype=float)
        energy_hi = np.asarray(energy_phaii.data.tstop, dtype=float)
        counts = np.asarray(
            energy_phaii.to_lightcurve().counts, dtype=float
        ).reshape(-1)

        if (
            energy_lo.shape != observed.shape
            or energy_hi.shape != observed.shape
            or not np.allclose(energy_lo, edges[:-1], atol=1e-9, rtol=0)
            or not np.allclose(energy_hi, edges[1:], atol=1e-9, rtol=0)
        ):
            raise RuntimeError(f"{detector}: energy-selected bins misaligned")

        if (
            counts.shape != observed.shape
            or exposure.shape != observed.shape
            or lo.shape != observed.shape
            or hi.shape != observed.shape
            or not np.allclose(lo, edges[:-1], atol=1e-9, rtol=0)
            or not np.allclose(hi, edges[1:], atol=1e-9, rtol=0)
        ):
            raise RuntimeError(f"{detector}: duration bin alignment mismatch")
        if (
            not np.all(np.isfinite(counts))
            or np.any(counts < 0)
            or not np.all(np.isfinite(exposure))
            or np.any(exposure <= 0)
            or np.any(exposure > hi - lo + 1e-8)
        ):
            raise RuntimeError(
                f"{detector}: invalid individual-detector exposure or counts; "
                "inspect the affected bins instead of discarding them"
            )
        observed += counts

        if with_background:
            if detector not in models:
                raise RuntimeError(f"No background model for NaI {detector}")
            predicted_background += _background_counts_on_bins(
                models[detector], *prepared.spec.energy_range,
                lo, hi, exposure,
            )

    return observed, predicted_background


def _signed_t90_diagnostic(signed_counts, edges, frac_lo=0.05, frac_hi=0.95):
    """First upward signed-CDF crossings; also count possible ambiguities."""
    total = float(np.sum(signed_counts))
    if not np.isfinite(total) or total <= 0:
        return None
    cdf = np.r_[0.0, np.cumsum(signed_counts) / total]
    values = []
    for level in (frac_lo, frac_hi):
        hits = np.flatnonzero((cdf[:-1] < level) & (cdf[1:] >= level))
        if hits.size == 0:
            return None
        i = int(hits[0])
        crossing = edges[i] + (
            (level - cdf[i]) / (cdf[i + 1] - cdf[i])
        ) * (edges[i + 1] - edges[i])
        values.append((float(crossing), int(hits.size)))
    return values


def _pava_duration_cumulative(y):
    """Equal-weight least-squares nondecreasing projection (PAVA)."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.all(np.isfinite(y)):
        raise ValueError("Nonfinite or incorrectly shaped cumulative counts")
    blocks = []
    for value in y:
        blocks.append([float(value), 1])
        while (
            len(blocks) > 1
            and blocks[-2][0] / blocks[-2][1]
            > blocks[-1][0] / blocks[-1][1]
        ):
            total, count = blocks.pop()
            blocks[-1][0] += total
            blocks[-1][1] += count
    result = np.empty(len(y), dtype=float)
    index = 0
    for total, count in blocks:
        result[index:index + count] = total / count
        index += count
    return result


def _anchored_isotonic_duration_cumulative(signed_counts):
    """Project cumulative signed counts, fixing endpoints to 0 and net total."""
    signed = np.asarray(signed_counts, dtype=float)
    if signed.ndim != 1 or signed.size == 0 or not np.all(np.isfinite(signed)):
        raise ValueError("Invalid duration signed count array")
    raw = np.r_[0.0, np.cumsum(signed)]
    total = float(raw[-1])
    if total <= 0:
        raise RuntimeError(
            "isotonic_duration_nonpositive_signed_total: "
            f"signed total={total:.6f} counts"
        )
    projected = np.empty_like(raw)
    projected[0] = 0.0
    projected[-1] = total
    if signed.size > 1:
        projected[1:-1] = np.clip(
            _pava_duration_cumulative(raw[1:-1]), 0.0, total
        )
    if np.any(np.diff(projected) < -1e-8):
        raise RuntimeError("Isotonic duration CDF is not monotonic")
    return raw, projected


def _isotonic_duration_threshold(projected, edges, fraction):
    """Return first rising fractional crossing and exact-threshold plateau (ms)."""
    projected = np.asarray(projected, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if (
        projected.shape != edges.shape or edges.size < 2
        or not np.all(np.diff(edges) > 0)
    ):
        raise ValueError("Isotonic duration edges are invalid")
    target = float(fraction) * projected[-1]
    i = int(np.searchsorted(projected, target, side="left"))
    if not (0 < i < len(projected)) or projected[i] <= projected[i - 1]:
        raise RuntimeError("Isotonic duration threshold has no rising crossing")
    lo, hi = projected[i - 1], projected[i]
    t = float(
        edges[i - 1] + (target - lo) / (hi - lo)
        * (edges[i] - edges[i - 1])
    )
    right = i
    tol = 1e-12 * max(1.0, abs(projected[-1]))
    if abs(hi - target) <= tol:
        while (
            right + 1 < len(projected)
            and abs(projected[right + 1] - target) <= tol
        ):
            right += 1
    plateau_ms = float((edges[right] - edges[i]) * 1000.0)
    return t, plateau_ms


def _isotonic_background_subtracted_cdf(
    observed_counts, background_counts, edges, frac_lo, frac_hi
):
    """Return anchored isotonic counts, CDF, boundaries, and quality diagnostics.

    Background-subtracted cumulative counts use the EXACT equal-weight,
    endpoint-anchored isotonic method validated in the independent sample.
    No signed negative fluctuations are clipped before forming the cumulative
    counts. The projected bin counts are nonnegative solely as a consequence of
    the cumulative monotonic projection. The signed TOTAL is preserved.

    Z = net/sqrt(observed) is counting-only, ignoring background-fit uncertainty.
    Z and projection flags are not hard scientific detection thresholds.
    """
    observed = np.asarray(observed_counts, dtype=float).reshape(-1)
    background = np.asarray(background_counts, dtype=float).reshape(-1)
    edges = np.asarray(edges, dtype=float)
    if (
        observed.size == 0 or observed.shape != background.shape
        or edges.shape != (observed.size + 1,)
        or not np.all(np.diff(edges) > 0)
        or not np.all(np.isfinite(observed))
        or not np.all(np.isfinite(background))
        or np.any(observed < 0) or np.any(background < 0)
    ):
        raise ValueError("Invalid aligned observed/background duration bins")
    signed = observed - background
    raw, projected = _anchored_isotonic_duration_cumulative(signed)
    total = float(projected[-1])
    cdf_edges = projected / total
    counts = np.diff(projected)
    if not np.all(np.isfinite(counts)) or np.any(counts < -1e-8):
        raise RuntimeError("Invalid projected isotonic duration bin counts")
    counts = np.maximum(counts, 0.0)  # roundoff only, not raw signed clipping
    t_lo, plateau_lo = _isotonic_duration_threshold(projected, edges, frac_lo)
    t_hi, plateau_hi = _isotonic_duration_threshold(projected, edges, frac_hi)
    total_observed = float(observed.sum())
    total_background = float(background.sum())
    count_scale = float(np.sqrt(total_observed))
    counting_z = total / count_scale if count_scale > 0 else float("nan")
    max_projection_counts = float(np.max(np.abs(projected - raw)))
    projection_fraction = max_projection_counts / total
    projection_sigma = (
        max_projection_counts / count_scale if count_scale > 0 else float("nan")
    )
    # Match the independently audited review criterion. Plateau width is
    # recorded separately, not silently promoted to a calibrated rejection.
    review = (projection_fraction > 0.10 or projection_sigma > 2.0)
    if counting_z < 3.0:
        quality_class = "low_signal_lt3"
    elif counting_z < 5.0:
        quality_class = "marginal_signal_3to5"
    else:
        quality_class = (
            "high_signal_shape_review" if review
            else "high_signal_shape_stable"
        )
    raw_cdf = raw / total
    crossing_counts = []
    for level in (frac_lo, frac_hi):
        crossing_counts.append(int(np.count_nonzero(
            (raw_cdf[:-1] < level) & (raw_cdf[1:] >= level)
        )))
    quality = {
        "quality_class": quality_class,
        "counting_only_z": float(counting_z),
        "counting_only_z_ignores_background_fit_uncertainty": True,
        "observed_total": total_observed,
        "fitted_background_total": total_background,
        "signed_net_total": total,
        "negative_signed_bins": int(np.count_nonzero(signed < 0)),
        "signed_crossings_lo": crossing_counts[0],
        "signed_crossings_hi": crossing_counts[1],
        "max_cdf_projection_change": float(projection_fraction),
        "projection_in_counting_sigmas": float(projection_sigma),
        "review_projection_gt_0p1": bool(projection_fraction > 0.10),
        "review_projection_gt_2_counting_sigmas": bool(projection_sigma > 2.0),
        "isotonic_plateau_lo_ms": float(plateau_lo),
        "isotonic_plateau_hi_ms": float(plateau_hi),
        "review_threshold_plateau": bool(plateau_lo > 0 or plateau_hi > 0),
        "resolution_limited_one_bin": bool(observed.size == 1),
        "frac_lo": float(frac_lo),
        "frac_hi": float(frac_hi),
    }
    return counts, cdf_edges, t_lo, t_hi, quality


def _duration_grid_from_bb_interval(tstart, tstop, dt):
    """Cover the entire BB interior, including partial endpoint fine bins.

    Unlike to_phaii(..., bin_by_time) on merged detectors, grid construction
    never depends on merged-event deadtime, counts, or detector availability.
    """
    start, stop, dt = float(tstart), float(tstop), float(dt)
    if not all(np.isfinite((start, stop, dt))) or dt <= 0 or stop <= start:
        raise RuntimeError("Invalid BB duration interval or fine-bin width")
    first = int(np.ceil(start / dt))
    last = int(np.floor(stop / dt))
    if last - first > 1000000:
        raise RuntimeError("Duration interval has >1,000,000 fine bins")
    inside = dt * np.arange(first, last + 1, dtype=float)
    tolerance = 1e-10 * dt
    inside = inside[(inside > start + tolerance) & (inside < stop - tolerance)]
    edges = np.r_[start, inside, stop]
    if np.any(np.diff(edges) <= 0):
        raise RuntimeError("Non-increasing BB duration fine-bin edges")
    return edges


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
        duration_err (float): Approximate counting-only FRMS duration error
            in seconds, or NaN when not available.
        burst_dir (str or pathlib.Path, optional): Burst-data directory used
            to determine the plot output location.
        mode (str, optional): Duration mode used in the output filename.
    """

    plt.figure(figsize=(5, 5))

    plt.step(selected_edges, cdf_edges, where="post", color="k", lw=2, label="CDF")

    # Display the approximate counting-only FRMS bounds when available.
    # They do not include uncertainty in the fitted background or BB edges.
    has_uncertainty = (
        np.isfinite(duration_err)
        and np.all(np.isfinite(cdf_lower))
        and np.all(np.isfinite(cdf_upper))
    )

    if has_uncertainty:
        plt.fill_between(
            selected_edges,
            cdf_lower,
            cdf_upper,
            step="post",
            color="gray",
            alpha=0.35,
            label="Approx. counting-only FRMS",
        )

    # Mark the cumulative-count fractions defining the duration and their
    # corresponding crossing times.
    plt.axhline(frac_lo, color="C0", ls="--", alpha=0.6)
    plt.axhline(frac_hi, color="C1", ls="--", alpha=0.6)

    plt.axvline(
        t_lo,
        color="C0",
        ls="--",
        label=f"{int(frac_lo * 100)}% crossing",
    )
    plt.axvline(
        t_hi,
        color="C1",
        ls="--",
        label=f"{int(frac_hi * 100)}% crossing",
    )

    # Show crossing-time uncertainty intervals only when the statistical
    # uncertainty calculation has produced valid bounds.
    if has_uncertainty:
        plt.axvspan(t_lo_l, t_lo_u, color="C0", alpha=0.15)
        plt.axvspan(t_hi_l, t_hi_u, color="C1", alpha=0.15)

    # Label the estimate as approximate rather than a calibrated 1-sigma band.
    if has_uncertainty:
        duration_text = (
            f"{duration_label} = {duration:.6f} ± {duration_err:.6f} s (approx.)"
        )
    else:
        duration_text = (
            f"{duration_label} = {duration:.6f} s "
            "(uncertainty not estimated)"
        )

    plt.plot([], [], " ", label=duration_text)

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
        burst_root = burst_output_dir_from_data_dir(burst_dir)
        burst_name = burst_root.name

        outdir = burst_root / "duration_plots"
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

    timing_config["duration"][result.mode]["estimator"] = result.quality["estimator"]
    timing_config["duration"][result.mode]["quality"] = dict(result.quality)
    save_burst_timing_config(burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(burst_dir)}")


def run(session, mode: str = "t90") -> DurationResult:
    """Measure duration within the interior Bayesian-Blocks interval.

    T50 and T90 use the 25--75% and 5--95% crossings of the endpoint-anchored
    isotonic background-subtracted CDF. T100 is the exact interior BB width
    (second to penultimate edge), without background subtraction or a
    percentile-derived duration. Native BB results use detector-resolved
    timing streams; legacy merged-stream results retain a provenance warning.

    Args:
        session (dict): Analysis state with ``prep`` and ``bb_result``; T50
            and T90 also require ``bkgd_fit`` with detector backgrounds.
        mode (str, optional): ``"t50"``, ``"t90"`` (default), or ``"t100"``.

    Returns:
        (:class:`~mural.t90_analysis.DurationResult`): Duration, trigger-relative
            crossing or boundary times,
            fine-bin products, approximate FRMS errors when available, and
            quality diagnostics. The CDF plot and timing YAML are saved.
    """
    prep = session.get("prep")
    bb_result = session.get("bb_result")
    if prep is None or bb_result is None:
        raise ValueError("Duration requires prep and bb_result")
    mode = mode.lower()
    mode_cfg = _mode_config(mode)
    frac_lo, frac_hi = mode_cfg["frac_lo"], mode_cfg["frac_hi"]
    label = mode_cfg["label"]

    # Prefer dedicated NaI duration segmentation if the installed BB pipeline
    # supplies it. Do not silently use a NaI+BGO segmentation for durations.
    dedicated = getattr(bb_result, "duration_edges", None)
    if dedicated is None and any(
        not det.spec.use_for_timing for det in prep.prepared_detectors
    ):
        raise RuntimeError(
            "Duration BB edges must use the timing-detector subset "
            "when other detectors are present"
        )
    bb_edges = np.asarray(
        dedicated if dedicated is not None else bb_result.edges, dtype=float
    )
    if (bb_edges.ndim != 1 or len(bb_edges) < 4
            or not np.all(np.isfinite(bb_edges))
            or not np.all(np.diff(bb_edges) > 0)):
        raise RuntimeError("Insufficient or invalid Bayesian Blocks duration edges")
    # Established interior-block convention; use exactly these boundaries.
    burst_tstart = float(bb_edges[1])
    burst_tstop = float(bb_edges[-2])
    selected_edges = _duration_grid_from_bb_interval(
        burst_tstart, burst_tstop, bb_result.dt
    )

    # Source TTE selection was energy-first in preprocessing. Detector-resolved
    # counts use prepared timing streams, NOT merged/de-duplicated timestamps.
    # Full-energy detector TTE supplies the exposure for the background model.
    observed_counts, background_counts = _duration_detector_counts(
        session, selected_edges, with_background=(mode != "t100")
    )
    selected_errors = np.sqrt(observed_counts)

    if mode in ("t50", "t90"):
        selected_counts, cdf_edges, t_lo, t_hi, quality = (
            _isotonic_background_subtracted_cdf(
                observed_counts, background_counts, selected_edges,
                frac_lo, frac_hi
            )
        )
        estimator = "anchored_isotonic_background_subtracted"
    else:
        # Interval-defined duration: do not conflate T100 with a source CDF.
        selected_counts = observed_counts.copy()
        total = float(selected_counts.sum())
        if total > 0:
            cdf_edges = np.r_[0.0, np.cumsum(selected_counts) / total]
        else:
            # T100 still has BB boundaries; do not invent a uniform photon CDF.
            cdf_edges = np.full(len(selected_edges), np.nan)
        t_lo, t_hi = burst_tstart, burst_tstop
        quality = {"quality_class": "bb_interval_only",
                   "observed_total": total}
        estimator = "bayesian_blocks_interior_interval"

    quality["estimator"] = estimator
    quality["duration_bb_uses_dedicated_nai_edges"] = bool(dedicated is not None)
    quality["bb_timestamp_deduplication_audit_pending"] = (
        getattr(bb_result, "event_source", "legacy_merged")
        not in {"nai_detector_resolved", "detector_resolved"}
    )
    quality["fine_bin_width_s"] = float(bb_result.dt)
    quality["endpoint_partial_bins_included"] = True
    # The central t_lo/t_hi above are unchanged. Apply the fast counting-only
    # FRMS crossing band to the existing isotonic CDF only for T50/T90.
    # This is a conditional counting-only approximation, not a calibrated CI.
    t_lo_err = t_hi_err = duration_err = float("nan")
    cdf_upper = np.full_like(cdf_edges, np.nan)
    cdf_lower = np.full_like(cdf_edges, np.nan)
    t_lo_l = t_lo_u = t_lo
    t_hi_l = t_hi_u = t_hi
    quality["duration_uncertainty_method"] = "not_estimated_bb_interval"
    quality["duration_uncertainty_status"] = "not_estimated"
    if mode in ("t50", "t90"):
        uncertainty = _fast_duration_frms_uncertainty(
            cdf_edges, selected_edges, observed_counts,
            quality["signed_net_total"], frac_lo, frac_hi,
        )
        quality["duration_uncertainty_method"] = (
            "approx_totvar_frms_counting_only_fixed_background_bb"
        )
        quality["duration_uncertainty_status"] = uncertainty["status"]
        quality["duration_uncertainty_frms"] = uncertainty["frms"]
        quality["duration_uncertainty_calibrated"] = False
        quality["duration_uncertainty_background_fit_propagated"] = False
        quality["duration_uncertainty_bb_boundaries_propagated"] = False
        quality["duration_uncertainty_isotonic_projection_propagated"] = False
        if uncertainty["status"] == "valid":
            cdf_upper = uncertainty["cdf_upper"]
            cdf_lower = uncertainty["cdf_lower"]
            t_lo_l, t_lo_u = uncertainty["t_lo_l"], uncertainty["t_lo_u"]
            t_hi_l, t_hi_u = uncertainty["t_hi_l"], uncertainty["t_hi_u"]
            t_lo_err, t_hi_err = uncertainty["t_lo_err"], uncertainty["t_hi_err"]
            duration_err = uncertainty["duration_err"]
    duration = float(t_hi - t_lo)
    if not np.isfinite(duration) or duration <= 0:
        raise RuntimeError("Nonpositive measured duration")
    if np.isfinite(duration_err):
        print(f"{label} = {duration:.6f} ± {duration_err:.6f} s "
              f"[approx. counting-only FRMS; {estimator}; "
              f"quality={quality['quality_class']}]")
    else:
        print(f"{label} = {duration:.6f} s [{estimator}; "
              f"quality={quality['quality_class']}; uncertainty "
              f"{quality['duration_uncertainty_status']}]")
    _plot_duration_cdf(
        selected_edges, cdf_edges, cdf_upper, cdf_lower,
        frac_lo, frac_hi, t_lo, t_hi,
        t_lo_l, t_lo_u, t_hi_l, t_hi_u,
        label, duration, duration_err,
        burst_dir=prep.config.burst_dir, mode=mode,
    )
    result = DurationResult(
        mode=mode, duration=duration, duration_err=duration_err,
        frac_lo=frac_lo, frac_hi=frac_hi,
        t_lo=t_lo, t_hi=t_hi, t_lo_err=t_lo_err, t_hi_err=t_hi_err,
        burst_tstart=burst_tstart, burst_tstop=burst_tstop,
        selected_edges=selected_edges,
        selected_counts=selected_counts,
        selected_errors=selected_errors,
        cdf_edges=cdf_edges,
        cdf_upper=cdf_upper, cdf_lower=cdf_lower,
        quality=quality,
    )
    _save_duration_timing_config(session, result)
    return result
