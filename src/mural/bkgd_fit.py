"""Fit detector backgrounds for Fermi GBM burst analyses.

This module evaluates polynomial background models for NaI and optional BGO
data, selects the preferred order with sequential F-tests, integrates the
chosen model over configured energy ranges, and persists reproducible fit
settings and diagnostics. Explicit protected intervals and adaptive limits on
candidate polynomial orders are opt-in. The default path uses BB-derived
exclusion and may reuse saved polynomial orders. GDT performs the fitting;
MURAL manages detector grouping, order selection and provenance.
"""

from dataclasses import dataclass, field
from math import isfinite
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import f as f_dist

from gdt.core.background.binned import Polynomial
from gdt.core.background.primitives import BackgroundChannelRates
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.fitter import BackgroundRates
from gdt.core.binning.unbinned import bin_by_time

from .detectors import PreparedDetector
from .config_loader import (
    load_burst_defaults,
    save_burst_defaults,
    burst_defaults_config_path,
)


@dataclass
class PolyFitResult:

    """Cached result for one polynomial background order.

    Attributes:
        order (int): Polynomial order used in the fit.
        stat_name (str): Name of the fit statistic reported by GDT.
        stat_total (float): Total fit statistic across all fitted channels.
        dof_total (float): Total degrees of freedom across all fitted channels.
        background_rates (BackgroundRates | None): Background model
            interpolated onto the PHAII time bins, or ``None`` for aggregated
            detector-group order diagnostics.
    """

    order: int
    stat_name: str
    stat_total: float
    dof_total: float
    background_rates: Optional[BackgroundRates]


@dataclass
class BackgroundFitSummary:

    """Selected background model and diagnostics for one detector group.

    Attributes:
        best_order (int): Preferred polynomial order.
        ftest (list[dict]): Sequential F-test results used for model selection.
        tested_orders (dict[int, PolyFitResult]): Cached results for every
            fitted polynomial order.
        chosen_background (BackgroundRates | None): Interpolated background
            model for the selected order when a single detector-group model
            exists.
        integrated_background (:class:`~gdt.core.background.primitives.BackgroundChannelRates`):
            Energy-selected background product used by
            downstream timing and light-curve analyses.
        adaptive_order (dict, optional): Per-group usable-bin counts, requested and eligible
            orders, and selection diagnostics when adaptive selection is enabled.
    """

    best_order: int
    ftest: List[dict]
    tested_orders: Dict[int, PolyFitResult]
    chosen_background: Optional[BackgroundRates]
    integrated_background: Any
    adaptive_order: Optional[dict] = None


@dataclass
class BackgroundFitResult:

    """Background-fit products grouped by detector background behavior.

    Attributes:
        groups (dict[str, BackgroundFitSummary]): Background-fit summaries
            keyed by the detector background-group identifier.
        detector_backgrounds (dict[str, BackgroundRates]): Selected
            background model for each individual detector, keyed by detector
            name.
        fit_settings (dict, optional): Actual fitting intervals and settings, including optional
            explicit-window and adaptive-order provenance; may be None for
            the separate catalog pilot result.
    """

    groups: Dict[str, BackgroundFitSummary]
    detector_backgrounds: Dict[str, BackgroundRates] = field(
        default_factory=dict
    )
    # Actual in-memory fit provenance, not reconstructed from BB boundaries.
    fit_settings: Optional[dict] = None

    @property
    def nai(self):
        """Compatibility access to the legacy NaI background group."""
        return self.groups.get("nai")

    @property
    def bgo(self):
        """Compatibility access to the legacy BGO background group."""
        return self.groups.get("bgo")


def choose_poly_order_f_test(orders, chi2_totals, dof_totals, alpha=0.05):

    """Select a polynomial order with sequential nested-model F-tests.

    Args:
        orders: Polynomial orders arranged from lowest to highest complexity.
        chi2_totals: Total chi-square value for each tested order.
        dof_totals: Total degrees of freedom for each tested order.
        alpha (float): Significance threshold for accepting the more complex
            model.

    Returns:
        tuple[int, list[dict]]: Selected polynomial order and diagnostics for
            each sequential model comparison.
    """

    chi2 = np.asarray(chi2_totals, dtype=float)
    dof = np.asarray(dof_totals, dtype=float)

    results = []
    best_idx = 0

    # Increase model complexity only while each additional polynomial term
    # provides a statistically significant improvement, stopping at the first
    # non-significant comparison to avoid overfitting.
    for i in range(len(orders) - 1):
        chi2_L, dof_L = chi2[i], dof[i]
        chi2_H, dof_H = chi2[i + 1], dof[i + 1]

        dfn = dof_L - dof_H
        dfd = dof_H

        if dfn <= 0:
            results.append({
                "compare": f"{orders[i]} vs {orders[i + 1]}",
                "F": np.nan,
                "p": np.nan,
                "note": "Non-positive dof difference; cannot F-test",
            })
            break

        F = ((chi2_L - chi2_H) / dfn) / (chi2_H / dfd)

        if F <= 0 or not np.isfinite(F):
            p = 1.0
        else:
            p = 1.0 - f_dist.cdf(F, dfn, dfd)

        results.append({
            "compare": f"{orders[i]} vs {orders[i + 1]}",
            "F": float(F),
            "p": float(p),
            "dfn": float(dfn),
            "dfd": float(dfd),
        })

        if p < alpha:
            best_idx = i + 1
        else:
            break

    return orders[best_idx], results


def _fit_orders_and_cache(
    phaii,
    time_ranges,
    orders: List[int],
) -> Dict[int, PolyFitResult]:

    """Fit each requested polynomial order and cache its outputs.

    Args:
        phaii: GDT PHAII data used for background fitting.
        time_ranges: Background-fit intervals in seconds.
        orders (list[int]): Polynomial orders to evaluate.

    Returns:
        dict[int, PolyFitResult]: Fit results keyed by polynomial order.
    """

    backfitter = BackgroundFitter.from_phaii(
        phaii,
        Polynomial,
        time_ranges=time_ranges
    )
    cached_results: Dict[int, PolyFitResult] = {}

    for order in orders:
        backfitter.fit(order=order)
        cached_results[order] = PolyFitResult(
            order=order,
            stat_name=str(backfitter.statistic_name),
            stat_total=float(np.sum(backfitter.statistic)),
            dof_total=float(np.sum(backfitter.dof)),
            background_rates=backfitter.interpolate_bins(
                phaii.data.tstart,
                phaii.data.tstop,
            ),
        )

    return cached_results


def _print_fit_diagnostics(label: str, fit_results: Dict[int, PolyFitResult]) -> None:

    """Print fit statistics for each tested polynomial order.

    Args:
        label (str): Detector-group label included in diagnostic output.
        fit_results (dict[int, PolyFitResult]): Cached fits keyed by order.
    """

    for order in sorted(fit_results):
        result = fit_results[order]
        print(label, order, result.stat_name, result.stat_total, result.dof_total)


def _summarize_detector_fit(
    label: str,
    fit_results: Dict[int, PolyFitResult],
    emin: float,
    emax: float,
    alpha: float,
) -> BackgroundFitSummary:

    """Select and summarize the preferred background model.

    Args:
        label (str): Detector-group label used in diagnostic output.
        fit_results (dict[int, PolyFitResult]): Cached fits keyed by order.
        emin (float): Lower integration energy in keV.
        emax (float): Upper integration energy in keV.
        alpha (float): Significance threshold for sequential F-tests.

    Returns:
        BackgroundFitSummary: Selected order, F-test diagnostics, cached fits,
            interpolated background, and energy-integrated background.
    """

    orders = sorted(fit_results)
    stats = [fit_results[order].stat_total for order in orders]
    dofs = [fit_results[order].dof_total for order in orders]

    best_order, ftest = choose_poly_order_f_test(orders, stats, dofs, alpha=alpha)
    chosen_fit = fit_results[best_order]

    print(f"Best {label} order:", best_order)

    return BackgroundFitSummary(
        best_order=best_order,
        ftest=ftest,
        tested_orders=fit_results,
        chosen_background=chosen_fit.background_rates,
        integrated_background=chosen_fit.background_rates.integrate_energy(emin, emax),
    )


def _fit_background_group(
    group_name,
    detectors,
    cfg,
    src_start,
    src_stop,
    bin_rate,
    orders,
    alpha,
    *,
    fit_ranges=None,
    min_bins_per_coefficient=None,
):
    """Fit one detector background group using shared polynomial-order selection.

    Detectors in the same background group share polynomial-order selection,
    while each detector retains its own fitted background model.

    Args:
        group_name (str): Background-group identifier.
        detectors (list[PreparedDetector]): Prepared detectors in the group.
        cfg: Preprocessing configuration.
        src_start (float): Start of the excluded source interval.
        src_stop (float): Stop of the excluded source interval.
        bin_rate (float): Background PHAII bin width in seconds.
        orders (list[int]): Polynomial orders to test.
        alpha (float): Sequential F-test significance threshold.
        fit_ranges: Optional protected intervals in trigger-relative seconds.
            Only complete PHAII bins inside each interval are used.
        min_bins_per_coefficient: Optional adaptive full-bin candidate cap.

    Returns:
        tuple:
            BackgroundFitSummary:
                Selected group order and integrated group background.
            dict[str, BackgroundRates]:
                Selected detector-specific background models.
            list[tuple[float, float]]:
                Background-fit intervals shared by the detectors in the group.
    """

    if not detectors:
        raise RuntimeError(
            f"No detectors are available for background group '{group_name}'."
        )

    # An external window can differ from the previously fitted window.
    # Re-evaluate the supplied orders instead of reusing a stale YAML order.
    saved_order = (None if (fit_ranges is not None or
                            min_bins_per_coefficient is not None) else
                   _saved_order_for_background_fit(cfg, group_name))

    if saved_order is not None:
        print(
            f"Using saved {group_name.upper()} background polynomial order: "
            f"{saved_order}"
        )
        group_orders = [saved_order]
    else:
        group_orders = sorted(orders)

    if not group_orders:
        raise ValueError(
            f"No polynomial orders were provided for background group "
            f"'{group_name}'."
        )

    detector_names = []
    phaiis = []
    fitters = []
    fit_range = None
    usable_bins = {}
    adaptive_order = None

    for detector in detectors:
        if detector.spec.background_group != group_name:
            raise ValueError(
                f"Detector {detector.spec.name} belongs to background group "
                f"'{detector.spec.background_group}', not '{group_name}'."
            )

        detector_name = detector.spec.name.lower()

        phaii = detector.background_tte.to_phaii(
            bin_by_time,
            bin_rate,
            time_ref=0.0,
        )

        if fit_ranges is None:
            detector_range = _build_source_exclusion_range(
                phaii, src_start, src_stop,
            )
        else:
            detector_range = fit_ranges

        if min_bins_per_coefficient is not None:
            # Use actual full-width, positive-exposure GDT bins; never extend
            # the protected windows. A missing interval or internal gap fails.
            detector_range, counts = _adaptive_full_bin_ranges(
                phaii, detector_range, bin_rate,
            )
            usable_bins[detector_name] = counts
        elif fit_ranges is not None:
            detector_range = _full_bin_fit_ranges(phaii, fit_ranges)

        if fit_range is None:
            fit_range = detector_range
        elif not np.allclose(
            np.asarray(detector_range, dtype=float),
            np.asarray(fit_range, dtype=float),
            **({"rtol": 0.0, "atol": 1e-9} if (fit_ranges is not None or
               min_bins_per_coefficient is not None) else {}),
        ):
            raise RuntimeError(
                f"Detectors in background group '{group_name}' do not share "
                "the same background-fit time ranges."
            )

        fitters.append(
            BackgroundFitter.from_phaii(
                phaii,
                Polynomial,
                time_ranges=detector_range,
            )
        )
        phaiis.append(phaii)
        detector_names.append(detector_name)

    if min_bins_per_coefficient is not None:
        group_orders, adaptive_order = _adaptive_order_candidates(
            group_orders, usable_bins, min_bins_per_coefficient, group_name,
        )
        print(f"{group_name.upper()} adaptive background: "
              f"{adaptive_order['minimum_usable_bins']} usable full bins; "
              f"candidates {group_orders}")

    fit_results = {}
    ftest = []
    best_order = group_orders[0]
    current_order = None

    for order in group_orders:
        for fitter in fitters:
            fitter.fit(order=order)

        stat_names = {
            str(fitter.statistic_name)
            for fitter in fitters
        }

        if len(stat_names) != 1:
            raise RuntimeError(
                f"Background fitters in group '{group_name}' returned "
                "inconsistent statistics."
            )

        stat_name = stat_names.pop()

        stat_total = float(
            sum(
                np.sum(fitter.statistic)
                for fitter in fitters
            )
        )

        dof_total = float(
            sum(
                np.sum(fitter.dof)
                for fitter in fitters
            )
        )

        fit_results[order] = PolyFitResult(
            order=order,
            stat_name=stat_name,
            stat_total=stat_total,
            dof_total=dof_total,
            background_rates=None,
        )

        print(
            group_name.upper(),
            order,
            stat_name,
            stat_total,
            dof_total,
        )

        current_order = order

        if saved_order is not None:
            best_order = order
            break

        fitted_orders = sorted(fit_results)

        if len(fitted_orders) == 1:
            best_order = order
            continue

        stats = [
            fit_results[fitted_order].stat_total
            for fitted_order in fitted_orders
        ]
        dofs = [
            fit_results[fitted_order].dof_total
            for fitted_order in fitted_orders
        ]

        best_order, ftest = choose_poly_order_f_test(
            fitted_orders,
            stats,
            dofs,
            alpha=alpha,
        )

        if best_order != order:
            break

    print(f"Best {group_name.upper()} order:", best_order)

    if current_order != best_order:
        for fitter in fitters:
            fitter.fit(order=best_order)

    detector_backgrounds = {}
    integrated_backgrounds = []

    for detector, detector_name, phaii, fitter in zip(
        detectors,
        detector_names,
        phaiis,
        fitters,
    ):
        background = fitter.interpolate_bins(
            phaii.data.tstart,
            phaii.data.tstop,
        )

        detector_backgrounds[detector_name] = background

        integrated = background.integrate_energy(
            *detector.spec.energy_range
        )

        integrated_backgrounds.append(integrated)

    if len(integrated_backgrounds) == 1:
        integrated_background = integrated_backgrounds[0]
        chosen_background = detector_backgrounds[detector_names[0]]
    else:
        channel_backgrounds = []

        for integrated in integrated_backgrounds:
            channel_backgrounds.append(
                BackgroundChannelRates(
                    np.asarray(integrated.rates)[:, None],
                    np.asarray(integrated.rate_uncertainty)[:, None],
                    integrated.tstart,
                    integrated.tstop,
                    np.array([0]),
                    exposure=integrated.exposure,
                )
            )

        integrated_background = BackgroundChannelRates.sum_time(
            channel_backgrounds
        )
        chosen_background = None

    summary = BackgroundFitSummary(
        best_order=best_order,
        ftest=ftest,
        tested_orders=fit_results,
        chosen_background=chosen_background,
        integrated_background=integrated_background,
    )

    if adaptive_order is not None:
        adaptive_order.update({
            "tested_orders": sorted(fit_results),
            "selected_order": int(best_order),
        })
        summary.adaptive_order = adaptive_order

    return summary, detector_backgrounds, fit_range


def _build_source_exclusion_range(
    phaii,
    src_start: float,
    src_stop: float,
) -> List[Tuple[float, float]]:

    """Build background-fit intervals that exclude the burst.

    Args:
        phaii: GDT PHAII data defining the available time range.
        src_start (float): Excluded source-window start in seconds.
        src_stop (float): Excluded source-window stop in seconds.

    Returns:
        list[tuple[float, float]]: Pre- and post-source intervals spanning the
            available PHAII data.
    """

    t0 = float(phaii.data.tstart[0])
    t1 = float(phaii.data.tstop[-1])
    return [(t0, src_start), (src_stop, t1)]


def _full_bin_fit_ranges(phaii, ranges, *, eligible=None):
    """Restrict protected intervals to actual, contiguous complete GDT bins.

    Do not round outward across a catalog exclusion or invent a time grid.
    A nanosecond tolerance accommodates floating-point bin-edge arithmetic.
    GDT still performs the actual time selection and polynomial fit.
    """
    lo = np.asarray(phaii.data.tstart, dtype=float)
    hi = np.asarray(phaii.data.tstop, dtype=float)
    if (lo.ndim != 1 or hi.shape != lo.shape or not lo.size or
            not np.all(np.isfinite(lo)) or not np.all(np.isfinite(hi)) or
            np.any(hi <= lo) or np.any(np.diff(lo) <= 0)):
        raise ValueError("Invalid GDT background time grid")
    result = []
    for start, stop in ranges:
        mask = (lo >= start - 1e-9) & (hi <= stop + 1e-9)
        if eligible is not None:
            mask &= eligible
        inside = np.flatnonzero(mask)
        if not inside.size:
            raise ValueError(f"No complete background bins in protected interval {(start, stop)}")
        if (np.any(np.diff(inside) != 1) or
                not np.allclose(hi[inside[:-1]], lo[inside[1:]], rtol=0, atol=1e-9)):
            raise ValueError(f"Noncontiguous background bins in protected interval {(start, stop)}")
        result.append((float(lo[inside[0]]), float(hi[inside[-1]])))
    return result


def _adaptive_full_bin_ranges(phaii, ranges, bin_rate):
    """Select complete, positive-exposure bins from the GDT time grid.

    Args:
        phaii (:class:`~gdt.core.phaii.Phaii`): Binned detector data.
        ranges (list of (float, float)): Protected trigger-relative intervals
            in seconds.
        bin_rate (float): Required full bin width in seconds.

    Returns:
        (tuple): Actual fitting intervals and usable bin counts per interval.

    Raises:
        ValueError: If the time grid or exposure is invalid, or an interval
            lacks contiguous usable bins.
    """
    ranges = validate_ranges(ranges)
    lo = np.asarray(phaii.data.tstart, dtype=float)
    hi = np.asarray(phaii.data.tstop, dtype=float)
    exposure = np.asarray(phaii.data.exposure, dtype=float)
    if exposure.shape != lo.shape or hi.shape != lo.shape:
        raise ValueError("Invalid GDT background exposure or time grid")
    eligible = (np.isclose(hi - lo, bin_rate, rtol=0, atol=1e-9) &
                np.isfinite(exposure) & (exposure > 0))
    actual = _full_bin_fit_ranges(phaii, ranges, eligible=eligible)
    counts = [int(np.count_nonzero(eligible & (lo >= start - 1e-9) &
                                  (hi <= stop + 1e-9)))
              for start, stop in actual]
    return actual, counts


def _adaptive_order_candidates(orders, usable_bins, minimum, group_name):
    """Limit orders using the smallest usable bin count in a group.

    Args:
        orders (list of int): Requested polynomial orders.
        usable_bins (dict): Usable bin counts per interval, keyed by detector.
        minimum (int): Minimum number of bins per polynomial coefficient.
        group_name (str): Background group identifier for diagnostics.

    Returns:
        (tuple): Eligible orders and adaptive-selection metadata.

    Raises:
        ValueError: If no requested order satisfies the bin-count requirement.
    """
    n = min(sum(counts) for counts in usable_bins.values())
    cap = n // minimum - 1
    candidates = [int(order) for order in orders if order <= cap]
    if not candidates:
        raise ValueError(
            f"Insufficient usable full background bins for requested "
            f"polynomial orders in {group_name}: {n} bins, "
            f"{minimum} bins per coefficient, requested {orders}"
        )
    return candidates, {
        "revision": "adaptive_background_order_20261124",
        "min_bins_per_coefficient": int(minimum),
        "usable_bins_by_detector_and_interval": usable_bins,
        "minimum_usable_bins": int(n),
        "maximum_order_by_exposure": int(cap),
        "requested_orders": [int(order) for order in orders],
        "candidate_orders": candidates,
        "reduction_reason": ("insufficient_full_bins_for_higher_orders"
                             if candidates != list(orders) else None),
    }


def validate_ranges(ranges):
    """Return strictly ordered, nonoverlapping finite intervals; reject bad plans."""
    if not isinstance(ranges, (list, tuple)) or len(ranges) < 2:
        raise ValueError("Catalog background needs at least two fitting intervals")
    cleaned = []
    for pair in ranges:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("Every background interval must be [start, stop]")
        start, stop = map(float, pair)
        if not (isfinite(start) and isfinite(stop) and start < stop):
            raise ValueError("Background interval endpoints must be finite and increasing")
        if cleaned and start <= cleaned[-1][1]:
            raise ValueError("Background intervals must be ordered and disjoint")
        cleaned.append((start, stop))
    return cleaned


def _validate_explicit_fit_ranges(ranges, prep):
    """Validate protected intervals against the configured background window."""
    ranges = validate_ranges(ranges)
    origin = float(prep.event_t0)
    outer_lo = origin + float(prep.config.bkg_t0)
    outer_hi = origin + float(prep.config.bkg_t1)
    if not np.isfinite([outer_lo, outer_hi]).all() or outer_lo >= outer_hi:
        raise ValueError("Invalid configured background window")
    if ranges[0][0] < outer_lo - 1e-9 or ranges[-1][1] > outer_hi + 1e-9:
        raise ValueError("Explicit fit ranges must lie within the prepared background window")
    return ranges


def _ranges_to_yaml(time_ranges):

    """Convert time ranges into a YAML-safe representation.

    Args:
        time_ranges: Iterable of ``(start, stop)`` pairs in seconds, or
            ``None``.

    Returns:
        list[list[float]] | None: Interval boundaries rounded to six decimal
            places, or ``None`` when no ranges are provided.
    """

    if time_ranges is None:
        return None

    return [
        [round(float(start), 6), round(float(stop), 6)]
        for start, stop in time_ranges
    ]


def _ftest_to_yaml(ftest):

    """Convert F-test diagnostics into YAML-safe values.

    Args:
        ftest: Iterable of model-comparison dictionaries.

    Returns:
        list[dict]: Diagnostics with NumPy scalar values converted to native
            Python types for serialization.
    """

    out = []

    for item in ftest:
        clean = {}

        for key, value in item.items():
            if isinstance(value, (np.floating, np.integer)):
                clean[key] = float(value)
            elif value is None:
                clean[key] = None
            else:
                clean[key] = value

        out.append(clean)

    return out


def _background_summary_to_yaml(summary):

    """Convert a detector background summary into YAML-safe metadata.

    Args:
        summary (BackgroundFitSummary | None): Detector-group fit summary, or
            ``None`` when that detector group was not fitted.

    Returns:
        dict | None: Selected order, F-test diagnostics, and scalar statistics
            for each tested order, or ``None`` when no summary is available.
    """

    if summary is None:
        return None

    tested_orders = {}

    for order, result in summary.tested_orders.items():
        tested_orders[int(order)] = {
            "stat_name": result.stat_name,
            "stat_total": float(result.stat_total),
            "dof_total": float(result.dof_total),
        }

    return {
        "best_order": int(summary.best_order),
        "ftest": _ftest_to_yaml(summary.ftest),
        "tested_orders": tested_orders,
    }


def _background_fit_settings(alpha, orders, bin_rate, group_fit_ranges):
    """Record actual fit ranges at full precision for later spectral recovery."""
    return {
        "alpha": float(alpha),
        "requested_orders": [int(order) for order in orders],
        "bin_rate": float(bin_rate),
        "fit_time_ranges": {
            group: [[float(lo), float(hi)] for lo, hi in ranges]
            if ranges is not None else None
            for group, ranges in group_fit_ranges.items()
        },
    }


def _save_background_fit_defaults(
    session,
    result,
    alpha,
    orders,
    bin_rate,
    group_fit_ranges,
    *,
    requested_fit_ranges=None,
):

    """Persist background-fit settings and diagnostics for one burst.

    Args:
        session (dict): Shared analysis state containing the preprocessing
            result and burst configuration.
        result (BackgroundFitResult): Selected NaI and optional BGO fits.
        alpha (float): Significance threshold used for polynomial-order tests.
        orders: Polynomial orders considered during fitting.
        bin_rate (float): Background PHAII bin width in seconds.
        group_fit_ranges (dict[str, list[tuple[float, float]]]): Background-fit
            intervals keyed by detector background group.
        requested_fit_ranges: Optional caller-supplied trigger-relative intervals,
            distinct from the actual complete-bin fitting intervals.
    """

    prep = session["prep"]
    cfg = prep.config

    result.fit_settings = _background_fit_settings(
        alpha, orders, bin_rate, group_fit_ranges
    )
    if requested_fit_ranges is not None:
        result.fit_settings.update({
            "strategy": "explicit_fit_ranges",
            "time_reference": "trigger_relative_seconds",
            "event_t0": float(prep.event_t0),
            "window_time_reference": "analysis_event_relative_seconds",
            "requested_fit_ranges": [list(pair) for pair in requested_fit_ranges],
        })
    adaptive = {name: summary.adaptive_order
                for name, summary in result.groups.items()
                if getattr(summary, "adaptive_order", None) is not None}
    if adaptive:
        result.fit_settings.update({
            "strategy": ("explicit_fit_ranges" if requested_fit_ranges is not None
                         else "adaptive_bb_exclusion"),
            "time_reference": "trigger_relative_seconds",
            "event_t0": float(prep.event_t0),
            "adaptive_order_by_group": adaptive,
        })
    defaults = load_burst_defaults(cfg.burst_dir)

    if defaults is None:
        defaults = {}

    defaults["background_fit"] = {
        "alpha": float(alpha),
        "tested_orders": [int(order) for order in orders],
        "bin_rate": float(bin_rate),
        "background_window": {
            "start": float(cfg.bkg_t0),
            "stop": float(cfg.bkg_t1),
        },
        "source_window": {
            "start": float(cfg.src_t0),
            "stop": float(cfg.src_t1),
        },
        "fit_time_ranges": {
            group_name: _ranges_to_yaml(fit_ranges)
            for group_name, fit_ranges in group_fit_ranges.items()
        },
        "groups": {
            group_name: _background_summary_to_yaml(summary)
            for group_name, summary in result.groups.items()
        },
    }

    if requested_fit_ranges is not None or adaptive:
        defaults["background_fit"].update(result.fit_settings)
    save_burst_defaults(cfg.burst_dir, defaults)
    print(f"Saved burst defaults: {burst_defaults_config_path(cfg.burst_dir)}")


def _saved_order_for_background_fit(cfg, detector_key):

    """Load a previously selected polynomial order for one detector group.

    Args:
        cfg: Preprocessing configuration containing the burst directory.
        detector_key (str): Detector-group key, typically ``"nai"`` or
            ``"bgo"``.

    Returns:
        int | None: Saved best-fit polynomial order, or ``None`` when no valid
            background-fit setting is available.
    """

    defaults = load_burst_defaults(cfg.burst_dir)

    if defaults is None:
        return None

    background_fit = defaults.get("background_fit")

    if not isinstance(background_fit, dict):
        return None
    if (background_fit.get("strategy") in ("explicit_fit_ranges", "adaptive_bb_exclusion")
            or background_fit.get("adaptive_order_by_group")):
        return None  # do not reuse an opt-in window/exposure policy in default analyses

    detector_fit = None

    groups = background_fit.get("groups")

    if isinstance(groups, dict):
        detector_fit = groups.get(detector_key)

    # Preserve compatibility with older burst YAML files that stored
    # detector-group summaries directly under "nai" and "bgo".
    if detector_fit is None:
        detector_fit = background_fit.get(detector_key)

    if not isinstance(detector_fit, dict):
        return None

    best_order = detector_fit.get("best_order")

    if best_order is None:
        return None

    return int(best_order)


def run(
    session,
    alpha: float = 0.05,
    orders: Optional[List[int]] = None,
    *,
    fit_ranges=None,
    min_bins_per_coefficient: Optional[int] = None,
) -> BackgroundFitResult:

    """Fit detector-group polynomial backgrounds using GDT.

    Args:
        session (dict): Analysis state containing ``prep`` and ``bb_result``.
        alpha (float, optional): Significance level for the sequential F-tests.
            Default is 0.05.
        orders (list of int, optional): Candidate polynomial orders. Default
            is None (orders 0 through 4). The default fitting path may
            reuse a saved order instead. Supply a single order with explicit
            intervals to request a fixed-order fit.
        fit_ranges (list of (float, float), optional): Two or more ordered,
            disjoint background intervals in seconds relative to the instrument
            trigger. Intervals must lie within the prepared background window.
            Default is None, which uses the interior Bayesian-Block interval
            with 0.5 s of padding on each side as the exclusion interval.
        min_bins_per_coefficient (int, optional): Minimum number of full-width,
            positive-exposure bins per polynomial coefficient. Default is None
            (disabled). A value of 10 reproduces the catalog recovery policy.

    Returns:
        (:class:`~mural.bkgd_fit.BackgroundFitResult`): Detector backgrounds,
            group-level fit statistics, and fitting provenance.

    Raises:
        ValueError: If session products, intervals, or adaptive options are
            invalid, or the adaptive policy leaves no eligible candidate.
        RuntimeError: If no prepared detectors are available or background
            fitting fails.

    Note:
        The background bin width is the larger of 0.256 s and BB dt. Explicit
        intervals use complete GDT bins; the caller is responsible for choosing
        burst-free intervals. With adaptive selection, the smallest usable
        bin count across detectors in a group limits the polynomial order to
        floor(count / min_bins_per_coefficient) - 1. Each requested interval
        must contain usable contiguous bins. The sequential F-test selects
        the final order from the eligible candidates. Neither option expands
        fitting intervals or reuses cached polynomial orders.

        Per-detector backgrounds retain all native energy channels. Only
        the separate integrated background is energy-selected. Reuse these
        products for subsequent duration and spectral analyses. These options
        are available through the Python API, not the interactive menu.
    """

    prep = session["prep"]
    blocks = session["bb_result"]

    if prep is None:
        raise ValueError("session['prep'] is required for background fitting.")
    if blocks is None:
        raise ValueError("session['bb_result'] is required for background fitting.")

    cfg = prep.config
    orders = [0, 1, 2, 3, 4] if orders is None else list(orders)
    if min_bins_per_coefficient is not None:
        if (isinstance(min_bins_per_coefficient, (bool, np.bool_)) or
                not isinstance(min_bins_per_coefficient, (int, np.integer)) or
                min_bins_per_coefficient < 1):
            raise ValueError("min_bins_per_coefficient must be a positive integer or None")
        if (not orders or any(isinstance(order, (bool, np.bool_)) or
                not isinstance(order, (int, np.integer)) or order < 0
                for order in orders) or len(set(orders)) != len(orders)):
            raise ValueError("Adaptive background requires distinct nonnegative integer orders")
        min_bins_per_coefficient = int(min_bins_per_coefficient)

    if fit_ranges is None:
        bb_edges = blocks.edges
        if len(bb_edges) < 3:
            raise ValueError(
                "Bayesian Blocks must provide at least 3 edges to "
                "define a burst interval."
            )
        # Preserve the default first/last-block exclusion and 0.5-s padding.
        src_start = bb_edges[1] - 0.5
        src_stop = bb_edges[-2] + 0.5
    else:
        fit_ranges = _validate_explicit_fit_ranges(fit_ranges, prep)
        src_start = src_stop = None  # explicit ranges replace the BB exclusion

    # Never use background bins finer than 0.256 s.
    bin_rate = max(0.256, float(blocks.dt))

    # Retain full detector energy channels for GDT PHA/DRM fitting.
    # Only the separate integrated background uses the timing energy selection.
    # Group prepared detectors by their mission-independent background group.
    # Detectors in the same group share polynomial-order selection while each
    # detector retains its own fitted background model.
    detectors_by_group = {}

    for detector in prep.prepared_detectors:
        group_name = detector.spec.background_group
        detectors_by_group.setdefault(group_name, []).append(detector)

    if not detectors_by_group:
        raise RuntimeError(
            "No prepared detectors are available for background fitting."
        )

    groups = {}
    detector_backgrounds = {}
    group_fit_ranges = {}

    for group_name, group_detectors in detectors_by_group.items():
        (
            group_summary,
            group_backgrounds,
            fit_range,
        ) = _fit_background_group(
            group_name,
            group_detectors,
            cfg,
            src_start,
            src_stop,
            bin_rate,
            orders,
            alpha,
            **({"fit_ranges": fit_ranges} if fit_ranges is not None else {}),
            **({"min_bins_per_coefficient": min_bins_per_coefficient}
               if min_bins_per_coefficient is not None else {}),
        )

        groups[group_name] = group_summary
        detector_backgrounds.update(group_backgrounds)
        group_fit_ranges[group_name] = fit_range

    result = BackgroundFitResult(
        groups=groups,
        detector_backgrounds=detector_backgrounds,
        fit_settings=_background_fit_settings(
            alpha, orders, bin_rate, group_fit_ranges
        ),
    )

    # Preserve the existing background-fit YAML behavior while the
    # configuration representation is migrated to generic groups.
    saved_orders = {
        group_name: _saved_order_for_background_fit(cfg, group_name)
        for group_name in detectors_by_group
    }

    used_saved_orders = all(
        saved_order is not None
        for saved_order in saved_orders.values()
    )

    if used_saved_orders and fit_ranges is None and min_bins_per_coefficient is None:
        print("Keeping existing background_fit YAML diagnostics.")
    else:
        _save_background_fit_defaults(
            session,
            result,
            alpha,
            orders,
            bin_rate,
            group_fit_ranges,
            **({"requested_fit_ranges": fit_ranges} if fit_ranges is not None else {}),
        )
    return result
