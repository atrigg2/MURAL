"""GBM T50/T90 from signed cumulative counts with analytic uncertainties.

Bayesian Blocks define the fixed interval; detector-resolved fine bins and
GDT background predictions define the direct signed cumulative curve.
Fractional times use the first upward threshold contact, interpolated within
the fine bin. Later crossings are not examined in this baseline implementation.

First-order covariance propagation includes Poisson counting variance and
background-fit covariance. Default: one coherent uncertainty mode per detector
using GDT marginal rate errors; this is an approximation, not the true fit
covariance. An upstream covariance-factor provider can replace it. No Monte
Carlo, isotonic projection, or arbitrary error floors. All errors are conditional
on fixed BB boundaries, measured exposures and the chosen background model.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np

from .config_loader import (
    load_burst_timing_config,
    save_burst_timing_config,
    burst_timing_config_path,
    burst_output_dir_from_data_dir,
)


@dataclass
class DurationResult:
    """Nominal measurement and first-order conditional uncertainty.

    duration_err/t_lo_err/t_hi_err: propagated standard deviations, NaN if
    unavailable. ci fields are nominal +/- one standard deviation, NOT
    calibrated confidence limits. selected_errors are counting-only sqrt(N).
    background_count_errors are marginal fitted-background count errors.
    cdf_lower/upper are pointwise linearized bands, not simultaneous intervals.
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
    observed_counts: np.ndarray = field(default_factory=lambda: np.empty(0))
    background_counts: np.ndarray = field(default_factory=lambda: np.empty(0))
    background_count_errors: np.ndarray = field(default_factory=lambda: np.empty(0))
    duration_ci_lower: float = float("nan")
    duration_ci_upper: float = float("nan")
    duration_err_minus: float = float("nan")
    duration_err_plus: float = float("nan")
    t_lo_ci_lower: float = float("nan")
    t_lo_ci_upper: float = float("nan")
    t_hi_ci_lower: float = float("nan")
    t_hi_ci_upper: float = float("nan")
    duration_counting_err: float = float("nan")
    duration_background_err: float = float("nan")
    crossing_covariance: float = float("nan")
    cdf_sigma: np.ndarray = field(default_factory=lambda: np.empty(0))



FRACTIONS = (0.05, 0.25, 0.75, 0.95)
MODE_COLUMNS = {"t50": (1, 2), "t90": (0, 3)}


def _first_crossing(cumulative_fraction, edges, level):
    """First upward contact with level; ignore all later contacts.

    Return (time, bin index, fractional position within bin). The signed
    cumulative fraction need not be monotonic; do not use searchsorted or
    np.interp on it. Linear interpolation assumes a constant net rate only
    within the crossing fine bin, not across an entire Bayesian Block.
    """
    f = np.asarray(cumulative_fraction, dtype=float)
    edges = np.asarray(edges, dtype=float)
    if f.shape != edges.shape or f.ndim != 1 or f.size < 2:
        raise ValueError("Invalid CDF/time grid")
    hits = np.flatnonzero(f[1:] >= level)
    if not hits.size:
        raise RuntimeError("No fractional crossing found")
    j = int(hits[0])
    alpha = float((level - f[j]) / (f[j+1] - f[j]))
    time = float(edges[j] + alpha * (edges[j+1] - edges[j]))
    return time, j, alpha


def _signed_cdf(signed):
    """Keep every signed net count; normalize only if signed total is positive."""
    signed = np.asarray(signed, dtype=float)
    if signed.ndim != 1 or not signed.size or not np.all(np.isfinite(signed)):
        raise ValueError("Invalid signed counts")
    raw = np.r_[0.0, np.cumsum(signed)]
    total = float(raw[-1])
    if not np.isfinite(total) or total <= 0:
        raise RuntimeError("Nonpositive signed net total: duration unavailable")
    return raw / total, total


def _measure_crossings(cdf, edges):
    return [_first_crossing(cdf, edges, p) for p in FRACTIONS]


def _validate_counts(observed, background, edges):
    n, b, e = (np.asarray(x, dtype=float) for x in (observed, background, edges))
    if (n.ndim != 1 or not n.size or b.shape != n.shape or
            e.shape != (n.size + 1,) or not np.all(np.isfinite(e)) or
            not np.all(np.diff(e) > 0) or not np.all(np.isfinite(n)) or
            not np.all(np.isfinite(b)) or np.any(n < 0) or np.any(b < 0)):
        raise ValueError("Invalid duration count arrays or grid")
    return n, b, e


def _background_covariance_factor(products, edges, provider=None):
    """Return L such that Cov(background counts) = L @ L.T.

    Default: one column of marginal count errors per detector. Assumes
    perfectly positive temporal correlation within each detector and independent
    detectors; interpolated marginal errors and energy integration are inherited
    from GDT. This is NOT necessarily conservative for duration errors.
    A provider(edges, products) may supply the true JOINT factor on the summed
    count grid, including any cross-detector covariance. Columns are independent
    unit-variance modes. No dense time-by-time covariance is needed.
    """
    if provider is None:
        factor = np.column_stack([v["background_count_errors"]
                                  for v in products.values()])
    else:
        if not callable(provider):
            raise TypeError("background_covariance_factor must be callable")
        factor = np.asarray(provider(edges, products), dtype=float)
    if (factor.ndim != 2 or factor.shape[0] != len(edges)-1 or
            not np.all(np.isfinite(factor))):
        raise ValueError("Invalid background covariance factor (need bins x modes)")
    return factor


def _crossing_gradient(cdf, edges, total, level, crossing=None):
    """Local derivative of the selected first contact w.r.t. signed counts.

    At a crossing in bin j with partial fraction alpha, the equation
    sum(w_i S_i) = p sum(S_i) has weights 1 before j, alpha in j, 0 after j.
    Implicit differentiation gives dt/dS_i = (p-w_i)/signed_rate_j.
    At an exact vertex with unequal adjacent positive rates use the average
    of the one-sided derivatives and flag the approximation. At a plateau
    or tangency the local derivative is not defined; return unavailable.
    Later threshold contacts and changes of crossing branch are not modeled.
    """
    f = np.asarray(cdf, dtype=float)
    n = len(edges)-1
    time, j, alpha = (_first_crossing(f, edges, level)
                      if crossing is None else crossing)

    def in_bin(k, fraction):
        rate = total * (f[k+1]-f[k]) / (edges[k+1]-edges[k])
        if not np.isfinite(rate) or rate <= 0:
            return None
        w = np.zeros(n)
        w[:k] = 1.
        w[k] = fraction
        return (level-w)/rate

    g = in_bin(j, alpha)
    if g is None:
        return None, ["zero_crossing_slope"], []
    flags = []
    # Only inspect the immediately adjacent segment at an exact vertex.
    if f[j+1] == level:
        if j+1 >= n or f[j+2] <= level:
            return None, ["threshold_plateau_or_tangency"], []
        right = in_bin(j+1, 0.)
        if right is None:
            return None, ["zero_crossing_slope"], []
        if not np.allclose(g, right, rtol=1e-8, atol=0):
            flags.append("exact_vertex_mean_one_sided_gradient")
        g = (g+right)/2
        return g, flags, [(time, float(edges[j]), float(edges[j+2]), g)]
    return g, flags, [(time, float(edges[j]), float(edges[j+1]), g)]


def _analytic_uncertainty(observed, cdf, edges, total, factor, details=None):
    """Linearized covariance of normalized signed cumulative counts and times.

    V = diag(observed) + L L^T, assuming independent off-burst fit and on-burst
    counts. Poisson variance uses the observed-count plug-in (zero bins have
    zero plug-in variance). For gradients g,h, Cov = g^T V h. Prefix sums give
    the pointwise CDF variance in O(n * modes), without building V.
    """
    n = np.asarray(observed, dtype=float)
    f = np.asarray(cdf, dtype=float)
    l = np.asarray(factor, dtype=float)
    root_n = np.sqrt(n)
    prefix = np.r_[0., np.cumsum(n)]
    count_var = ((1-f)**2*prefix + f**2*(prefix[-1]-prefix))/total**2
    bg_var = np.zeros_like(f)
    # Process one covariance mode at a time to limit peak memory.
    for column in l.T:
        q = np.r_[0., np.cumsum(column)]
        bg_var += ((q-f*q[-1])/total)**2
    sigma = np.sqrt(np.maximum(count_var+bg_var, 0.))
    sigma[[0,-1]] = 0.
    def components(g):
        return g*root_n, g@l
    def variances(g):
        c, b = components(g)
        return float(c@c), float(b@b)
    def covariance(g,h):
        c,b = components(g)
        d,e = components(h)
        return float(c@d+b@e)
    crossing = {}
    if details is None:
        details = _measure_crossings(f, edges)
    for p, selected in zip(FRACTIONS, details):
        g, flags, segments = _crossing_gradient(f, edges, total, p, selected)
        if g is not None:
            for t, lo, hi, local_g in segments:
                err = np.sqrt(sum(variances(local_g)))
                if err > min(t-lo, hi-t):
                    flags.append("local_error_reaches_segment_edge")
                    break
        crossing[p] = (g, sorted(set(flags)))
    total_variance = float(n.sum()+np.sum(l.sum(axis=0)**2))
    return dict(cdf_sigma=sigma, total_variance=total_variance,
                crossing=crossing, variances=variances, covariance=covariance)


def _background_counts_on_bins(
    background, emin, emax, bin_lo, bin_hi, bin_exposure, with_errors=False
):
    """Estimate background counts in specified fine time bins.

    Args:
        with_errors (bool): Also return interpolated marginal count errors.
        background (:class:`~gdt.core.background.primitives.BackgroundRates`):
            Detector-specific fitted background.
        emin (float): Lower energy bound in keV.
        emax (float): Upper energy bound in keV.
        bin_lo (np.ndarray): Lower bin edges in trigger-relative seconds.
        bin_hi (np.ndarray): Upper bin edges in trigger-relative seconds.
        bin_exposure (np.ndarray): Effective detector exposure per bin in seconds.

    Returns:
        Counts, or (counts, marginal errors) if with_errors is True.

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

    counts = fine_rates * bin_exposure
    if not with_errors:
        return counts
    model_sigma = np.asarray(integrated.rate_uncertainty, dtype=float).reshape(-1)
    if (model_sigma.shape != model_rates.shape or
            not np.all(np.isfinite(model_sigma)) or np.any(model_sigma < 0)):
        raise ValueError("Invalid GDT background rate uncertainties")
    # Interpolating marginal standard deviations assumes local coherence.
    # The exact covariance of interpolated predictions is not available here.
    sigma = np.interp(fine_times, model_times, model_sigma) * bin_exposure
    return counts, sigma


def _duration_detector_counts(session, selected_edges, with_background=True,
                              return_details=False):
    """Sum timing-detector counts and predicted background on a common grid.

    GDT supplies counts from energy-selected source TTE and exposure from
    each detector's full-energy TTE, retaining deadtime outside the selected
    energy band. Never compute duration exposure from merged detector TTE.

    Args:
        session (dict): Prepared timing streams and, when requested, fitted
            detector backgrounds.
        selected_edges: Strictly increasing trigger-relative time edges in s.
        with_background (bool): Evaluate fitted background counts if True.
        return_details (bool): Also return per-detector counts, exposure and
            background marginal errors when applicable.

    Returns:
        tuple: Observed counts and predicted background counts per time bin;
            the latter is zero when background evaluation is disabled. A third
            detector-product dictionary is returned if return_details=True.
    """
    from gdt.core.binning.unbinned import bin_by_edges

    prep = session["prep"]
    edges = np.asarray(selected_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("Duration edges must form a strictly increasing grid")

    timing_detectors = prep.timing_detectors
    if not timing_detectors:
        raise RuntimeError("Duration requires prepared timing detector streams")

    observed = np.zeros(edges.size - 1, dtype=float)
    predicted_background = np.zeros_like(observed)
    products = {}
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
        if detector in products:
            raise RuntimeError(f"Duplicate timing detector: {detector}")
        observed += counts
        item = {"observed_counts": counts, "exposure": exposure,
                "energy_range": tuple(prepared.spec.energy_range)}
        products[detector] = item

        if with_background:
            if detector not in models:
                raise RuntimeError(f"No background model for NaI {detector}")
            prediction = _background_counts_on_bins(
                models[detector], *prepared.spec.energy_range,
                lo, hi, exposure, with_errors=return_details,
            )
            if return_details:
                b, sigma = prediction
                item["background_counts"] = b
                item["background_count_errors"] = sigma
            else:
                b = prediction
            predicted_background += b

    if return_details:
        return observed, predicted_background, products
    return observed, predicted_background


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


def _plot_duration_cdf(result, burst_dir):
    """Plot signed cumulative fractions and pointwise analytical bands."""
    r = result
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(r.selected_edges, r.cdf_edges, color="k", lw=1.8,
            label="Signed cumulative net counts" if r.mode != "t100" else "Observed counts")
    if np.all(np.isfinite(r.cdf_lower)) and np.all(np.isfinite(r.cdf_upper)):
        ax.fill_between(r.selected_edges, r.cdf_lower, r.cdf_upper,
                        color="gray", alpha=.28, label="Linearized ±1 SD (pointwise)")
    for p, t, lo, hi, color in (
        (r.frac_lo, r.t_lo, r.t_lo_ci_lower, r.t_lo_ci_upper, "C0"),
        (r.frac_hi, r.t_hi, r.t_hi_ci_lower, r.t_hi_ci_upper, "C1"),
    ):
        ax.axhline(p, color=color, ls=":", alpha=.6)
        ax.axvline(t, color=color, ls="--", label=f"{p:.0%} boundary")
        if np.isfinite(lo) and np.isfinite(hi):
            ax.axvspan(lo, hi, color=color, alpha=.13)
    ax.set(xlabel="Time relative to trigger (s)", ylabel="Cumulative fraction",
           xlim=(r.selected_edges[0], r.selected_edges[-1]), title=r.mode.upper())
    text = f"Nominal {r.mode.upper()} = {r.duration:.6g} s"
    if np.isfinite(r.duration_ci_lower):
        text += f"\nAnalytic SD: {r.duration_err:.6g} s"
    text += f"\n{r.quality['duration_uncertainty_status']}"
    ax.plot([], [], " ", label=text)
    ax.legend(fontsize=8)
    fig.tight_layout()
    root = burst_output_dir_from_data_dir(Path(burst_dir))
    outdir = root / "duration_plots"
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{root.name}_{r.mode}.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(f"Saved duration plot: {path}")


def _save_duration_timing_config(session, result):
    """Preserve the old YAML keys; append analytical fields and signed-count products."""
    r = result
    burst_dir = session["prep"].config.burst_dir
    timing_config = load_burst_timing_config(burst_dir) or {}
    duration = timing_config.setdefault("duration", {})
    scalar_names = (
        "duration", "duration_err", "frac_lo", "frac_hi", "t_lo", "t_hi",
        "t_lo_err", "t_hi_err", "burst_tstart", "burst_tstop",
        "duration_counting_err", "duration_background_err", "crossing_covariance",
        "duration_ci_lower", "duration_ci_upper",
        "duration_err_minus", "duration_err_plus", "t_lo_ci_lower",
        "t_lo_ci_upper", "t_hi_ci_lower", "t_hi_ci_upper",
    )
    record = {key: float(getattr(r, key)) for key in scalar_names}
    for key in ("selected_edges", "selected_counts", "selected_errors",
                "observed_counts", "background_counts", "background_count_errors",
                "cdf_sigma"):
        record[key] = np.asarray(getattr(r, key), dtype=float).tolist()
    record["estimator"] = r.quality["estimator"]
    record["quality"] = dict(r.quality)
    duration[r.mode] = record
    save_burst_timing_config(burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(burst_dir)}")


def _duration_boundaries(session):
    prep, bb_result = session.get("prep"), session.get("bb_result")
    if prep is None or bb_result is None:
        raise ValueError("Duration requires prep and bb_result")
    dedicated = getattr(bb_result, "duration_edges", None)
    if dedicated is None and any(not det.spec.use_for_timing
                                 for det in prep.prepared_detectors):
        raise RuntimeError("Duration BB edges must use the timing-detector subset")
    bb = np.asarray(dedicated if dedicated is not None else bb_result.edges, dtype=float)
    if (bb.ndim != 1 or bb.size < 4 or not np.all(np.isfinite(bb)) or
            not np.all(np.diff(bb) > 0)):
        raise RuntimeError("Insufficient or invalid Bayesian Blocks duration edges")
    edges = _duration_grid_from_bb_interval(bb[1], bb[-2], bb_result.dt)
    quality = {
        "duration_bb_uses_dedicated_nai_edges": bool(dedicated is not None),
        "bb_timestamp_deduplication_audit_pending": getattr(
            bb_result, "event_source", "legacy_merged") not in
            {"nai_detector_resolved", "detector_resolved"},
        "fine_bin_width_s": float(bb_result.dt),
        "endpoint_partial_bins_included": True,
        "resolution_limited_one_bin": bool(edges.size == 2),
        "duration_uncertainty_calibrated": False,
        "duration_uncertainty_bb_boundaries_propagated": False,
    }
    return bb, edges, quality


def run_many(session, modes=("t50", "t90", "t100"), *,
             background_covariance_factor=None, background_covariance_label=None,
             plot=True, save=True):
    """Measure durations and propagate first-order analytical uncertainties.

    background_covariance_factor: optional callable(edges, detector_products)
        -> L (n_bins, n_modes), in counts, satisfying Cov(B) = L @ L.T for
        summed detector background predictions. Can also be supplied via
        session['duration_background_covariance_factor']. Without it, GDT
        marginal errors define one fully coherent mode per detector.
    background_covariance_label: provenance label for the supplied factor.
    plot/save: preserve plot and timing YAML output; no simulation files.
    First upward contacts only; later contacts are deliberately ignored.
    The returned standard deviations are local approximations; review flags
    are not calibrated acceptance rules. T100 has no fixed-boundary error.
    """
    modes = tuple(dict.fromkeys(m.lower() for m in modes))
    if not modes:
        raise ValueError("At least one duration mode is required")
    for mode in modes:
        _mode_config(mode)
    bb, edges, base_quality = _duration_boundaries(session)
    need_background = any(m != "t100" for m in modes)
    n, b, products = _duration_detector_counts(
        session, edges, with_background=need_background, return_details=True)
    n, b, edges = _validate_counts(n, b, edges)
    if need_background:
        signed = n-b
        cdf, total = _signed_cdf(signed)
        details = _measure_crossings(cdf, edges)
        provider = (background_covariance_factor if background_covariance_factor is not None
                    else session.get("duration_background_covariance_factor"))
        factor = _background_covariance_factor(products, edges, provider)
        sig_b = np.sqrt(np.sum(factor**2, axis=1))
        analytic = _analytic_uncertainty(n, cdf, edges, total, factor, details)
        bg_method = ("gdt_marginal_fully_correlated_per_detector" if provider is None
                     else str(background_covariance_label or "user_supplied_joint_factor"))
        z_count = total/np.sqrt(n.sum())
        z_total = total/np.sqrt(analytic["total_variance"])
    results = {}
    nan = float("nan")
    for mode in modes:
        cfg = _mode_config(mode)
        lo, hi = cfg["frac_lo"], cfg["frac_hi"]
        quality = dict(base_quality)
        quality.update(duration_uncertainty_method="not_estimated_bb_interval" if mode == "t100" else "analytic_delta_method",
                       duration_uncertainty_status="not_estimated",
                       duration_uncertainty_background_fit_propagated=False,
                       duration_uncertainty_background_model_systematics_propagated=False)
        r = DurationResult(mode=mode, duration=nan, duration_err=nan,
                           frac_lo=lo, frac_hi=hi, t_lo=nan, t_hi=nan,
                           t_lo_err=nan, t_hi_err=nan, burst_tstart=float(bb[1]),
                           burst_tstop=float(bb[-2]), selected_edges=edges,
                           selected_counts=n.copy(), selected_errors=np.sqrt(n),
                           cdf_edges=np.full(edges.shape, nan),
                           cdf_upper=np.full(edges.shape, nan), cdf_lower=np.full(edges.shape, nan),
                           quality=quality, observed_counts=n.copy())
        if mode == "t100":
            r.t_lo, r.t_hi = float(bb[1]), float(bb[-2])
            if n.sum() > 0:
                r.cdf_edges = np.r_[0., np.cumsum(n)/n.sum()]
            quality.update(estimator="bayesian_blocks_interior_interval",
                           quality_class="bb_interval_only", observed_total=float(n.sum()))
        else:
            lcol, hcol = MODE_COLUMNS[mode]
            a, z = details[lcol], details[hcol]
            r.t_lo, r.t_hi = a[0], z[0]
            r.selected_counts, r.cdf_edges = signed.copy(), cdf.copy()
            r.background_counts, r.background_count_errors = b.copy(), sig_b.copy()
            r.cdf_sigma = analytic["cdf_sigma"].copy()
            r.cdf_lower, r.cdf_upper = cdf-r.cdf_sigma, cdf+r.cdf_sigma
            gl, flags_lo = analytic["crossing"][lo]
            gh, flags_hi = analytic["crossing"][hi]
            flags = set(flags_lo+flags_hi)
            if z_total < 5:
                flags.add("low_total_snr_review")
            if np.any(n == 0):
                flags.add("zero_observed_bins_poisson_plugin_variance")
            quality.update(estimator="direct_signed_cumulative_first_crossing",
                           quality_class="low_signal_lt3" if z_count < 3 else
                           "marginal_signal_3to5" if z_count < 5 else "signal_ge5",
                           counting_only_z=float(z_count), counting_plus_background_z=float(z_total),
                           observed_total=float(n.sum()), fitted_background_total=float(b.sum()),
                           signed_net_total=float(total),
                           negative_signed_bins=int(np.count_nonzero(signed < 0)),
                           crossing_policy="first_upward_contact",
                           later_crossings_evaluated=False,
                           duration_uncertainty_crossing_branch_changes_propagated=False,
                           cdf_min=float(cdf.min()), cdf_max=float(cdf.max()),
                           duration_uncertainty_background_fit_propagated=True,
                           background_marginal_errors_nonzero=bool(np.any(sig_b > 0)),
                           background_uncertainty_method=bg_method,
                           background_covariance_is_approximate=provider is None,
                           background_covariance_validated=False,
                           background_covariance_rank_columns=int(factor.shape[1]),
                           counting_variance_method="observed_poisson_plugin",
                           total_net_count_err=float(np.sqrt(analytic["total_variance"])),
                           duration_uncertainty_crossing_covariance_propagated=True)
            if base_quality["resolution_limited_one_bin"]:
                status = "resolution_limited_one_bin"
                flags.add(status)
            elif gl is None or gh is None:
                status = "nondifferentiable_crossing_uncertainty_unavailable"
            else:
                variance = analytic["variances"]
                vc, vb = variance(gh-gl)  # preserves covariance, stable numerically
                vl, vh = sum(variance(gl)), sum(variance(gh))
                cov = analytic["covariance"](gl, gh)
                if not np.all(np.isfinite([vc,vb,vl,vh,cov])) or vc+vb <= 0:
                    status = "nonfinite_or_degenerate_uncertainty_unavailable"
                else:
                    r.duration_counting_err, r.duration_background_err = np.sqrt(vc), np.sqrt(vb)
                    r.duration_err = float(np.sqrt(vc+vb))
                    r.t_lo_err, r.t_hi_err = float(np.sqrt(vl)), float(np.sqrt(vh))
                    r.crossing_covariance = cov
                    r.duration_err_minus = r.duration_err_plus = r.duration_err
                    r.duration_ci_lower = r.t_hi-r.t_lo-r.duration_err
                    r.duration_ci_upper = r.t_hi-r.t_lo+r.duration_err
                    r.t_lo_ci_lower, r.t_lo_ci_upper = r.t_lo-r.t_lo_err, r.t_lo+r.t_lo_err
                    r.t_hi_ci_lower, r.t_hi_ci_upper = r.t_hi-r.t_hi_err, r.t_hi+r.t_hi_err
                    if (r.duration_ci_lower <= 0 or r.duration_ci_upper > edges[-1]-edges[0] or
                        r.t_lo_ci_lower < edges[0] or r.t_hi_ci_upper > edges[-1]):
                        flags.add("linearized_bounds_reach_physical_limits")
                    status = "analytic_local_approximation_review" if flags else "analytic_local_approximation"
            quality["duration_uncertainty_status"] = status
            quality["analytic_review_flags"] = sorted(flags)
        r.duration = float(r.t_hi-r.t_lo)
        if not np.isfinite(r.duration) or r.duration <= 0:
            raise RuntimeError(f"{mode}: nonpositive measured duration")
        if np.isfinite(r.duration_err):
            print(f"{mode.upper()} = {r.duration:.6g} +/- {r.duration_err:.6g} s "
                  f"[analytic, conditional; {quality['duration_uncertainty_status']}]")
        else:
            print(f"{mode.upper()} = {r.duration:.6g} s; "
                  f"uncertainty: {quality['duration_uncertainty_status']}")
        results[mode] = r
    for r in results.values():
        if plot:
            _plot_duration_cdf(r, session["prep"].config.burst_dir)
        if save:
            _save_duration_timing_config(session, r)
    return results


def run(session, mode: str = "t90", **kwargs) -> DurationResult:
    """Backward-compatible single-mode entry point (no MC arguments)."""
    mode = mode.lower()
    return run_many(session, modes=(mode,), **kwargs)[mode]
