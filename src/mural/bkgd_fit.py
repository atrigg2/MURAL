"""Fit detector backgrounds for Fermi GBM burst analyses.

This module evaluates polynomial background models for NaI and optional BGO
data, selects the preferred order with sequential F-tests, integrates the
chosen model over configured energy ranges, and persists reproducible fit
settings and diagnostics.
"""

from dataclasses import dataclass, field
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
        integrated_background: Energy-selected background product used by
            downstream timing and light-curve analyses.
    """

    best_order: int
    ftest: List[dict]
    tested_orders: Dict[int, PolyFitResult]
    chosen_background: Optional[BackgroundRates]
    integrated_background: Any


@dataclass
class BackgroundFitResult:

    """Background-fit products grouped by detector background behavior.

    Attributes:
        groups (dict[str, BackgroundFitSummary]): Background-fit summaries
            keyed by the detector background-group identifier.
        detector_backgrounds (dict[str, BackgroundRates]): Selected
            background model for each individual detector, keyed by detector
            name.
    """

    groups: Dict[str, BackgroundFitSummary]
    detector_backgrounds: Dict[str, BackgroundRates] = field(
        default_factory=dict
    )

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

    saved_order = _saved_order_for_background_fit(cfg, group_name)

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

        detector_range = _build_source_exclusion_range(
            phaii,
            src_start,
            src_stop,
        )

        if fit_range is None:
            fit_range = detector_range
        elif not np.allclose(
            np.asarray(detector_range, dtype=float),
            np.asarray(fit_range, dtype=float),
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


def _save_background_fit_defaults(
    session,
    result,
    alpha,
    orders,
    bin_rate,
    group_fit_ranges,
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
    """

    prep = session["prep"]
    cfg = prep.config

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
) -> BackgroundFitResult:

    """Fit NaI and optional BGO backgrounds for one burst.

    Args:
        session (dict): Shared analysis state containing preprocessing and
            Bayesian-Blocks results.
        alpha (float): Significance threshold for sequential polynomial-order
            F-tests.
        orders (list[int] | None): Polynomial orders to test. Defaults to
            orders zero through four.

    Returns:
        BackgroundFitResult: Selected NaI and optional BGO background models
            with fit diagnostics.

    Raises:
        ValueError: If preprocessing or Bayesian-Blocks results are missing, or
            if Bayesian Blocks do not define a usable burst interval.
    """

    prep = session["prep"]
    blocks = session["bb_result"]

    if prep is None:
        raise ValueError("session['prep'] is required for background fitting.")
    if blocks is None:
        raise ValueError("session['bb_result'] is required for background fitting.")

    cfg = prep.config
    orders = [0, 1, 2, 3, 4] if orders is None else list(orders)

    bb_edges = blocks.edges
    if len(bb_edges) < 3:
        raise ValueError(
            "Bayesian Blocks must provide at least 3 edges to "
            "define a burst interval."
        )

    # Treat the first and last Bayesian Blocks as background-dominated
    # regions and pad the interior burst interval by 0.5 s.
    src_start = bb_edges[1] - 0.5
    src_stop = bb_edges[-2] + 0.5

    # Never use background bins finer than 0.256 s.
    bin_rate = max(0.256, float(blocks.dt))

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
        )

        groups[group_name] = group_summary
        detector_backgrounds.update(group_backgrounds)
        group_fit_ranges[group_name] = fit_range

    result = BackgroundFitResult(
        groups=groups,
        detector_backgrounds=detector_backgrounds,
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

    if used_saved_orders:
        print("Keeping existing background_fit YAML diagnostics.")
    else:
        _save_background_fit_defaults(
            session,
            result,
            alpha,
            orders,
            bin_rate,
            group_fit_ranges,
        )
    return result