from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import f as f_dist

from gdt.core.background.binned import Polynomial
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.fitter import BackgroundRates
from gdt.core.binning.unbinned import bin_by_time
from gdt.missions.fermi.gbm.tte import GbmTte


try:
    from modules.config_loader import (
        load_burst_defaults,
        save_burst_defaults,
        burst_defaults_config_path,
    )
except ImportError:
    from config_loader import (
        load_burst_defaults,
        save_burst_defaults,
        burst_defaults_config_path,
    )


@dataclass
class PolyFitResult:
    order: int
    stat_name: str
    stat_total: float
    dof_total: float
    background_rates: BackgroundRates


@dataclass
class BackgroundFitSummary:
    best_order: int
    ftest: List[dict]
    tested_orders: Dict[int, PolyFitResult]
    chosen_background: BackgroundRates
    integrated_background: Any


@dataclass
class BackgroundFitResult:
    nai: BackgroundFitSummary
    bgo: Optional[BackgroundFitSummary]


def choose_poly_order_f_test(orders, chi2_totals, dof_totals, alpha=0.05):
    """
    Sequential nested-model F-test using total chi^2 and total dof.

    orders:      list like [0,1,2,3,4]
    chi2_totals: list/array same length, total chi^2 for each order
    dof_totals:  list/array same length, total dof for each order
    alpha:       significance threshold (0.05 = 95% confidence)

    Returns:
      best_order, results
      where results is a list of dicts for each comparison.
    """
    chi2 = np.asarray(chi2_totals, dtype=float)
    dof = np.asarray(dof_totals, dtype=float)

    results = []
    best_idx = 0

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
    """
    Fit all requested polynomial orders once and cache the outputs.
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


def _build_source_exclusion_range(
    phaii,
    src_start: float,
    src_stop: float
) -> List[Tuple[float, float]]:
    t0 = float(phaii.data.tstart[0])
    t1 = float(phaii.data.tstop[-1])
    return [(t0, src_start), (src_stop, t1)]


def _ranges_to_yaml(time_ranges):
    if time_ranges is None:
        return None

    return [
        [round(float(start), 6), round(float(stop), 6)]
        for start, stop in time_ranges
    ]


def _ftest_to_yaml(ftest):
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
    nai_fit_ranges,
    bgo_fit_ranges,
):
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
            "nai": _ranges_to_yaml(nai_fit_ranges),
            "bgo": _ranges_to_yaml(bgo_fit_ranges),
        },
        "nai": _background_summary_to_yaml(result.nai),
        "bgo": _background_summary_to_yaml(result.bgo),
    }

    save_burst_defaults(cfg.burst_dir, defaults)
    print(f"Saved burst defaults: {burst_defaults_config_path(cfg.burst_dir)}")


def _saved_order_for_background_fit(cfg, detector_key):
    defaults = load_burst_defaults(cfg.burst_dir)

    if defaults is None:
        return None

    background_fit = defaults.get("background_fit")

    if not isinstance(background_fit, dict):
        return None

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
    orders: Optional[List[int]] = None
) -> BackgroundFitResult:
    prep = session["prep"]
    blocks = session["bb_result"]

    if prep is None:
        raise ValueError("session['prep'] is required for background fitting.")
    if blocks is None:
        raise ValueError("session['bb_result'] is required for background fitting.")

    cfg = prep.config
    orders = [0, 1, 2, 3, 4] if orders is None else list(orders)

    nai_bkgds = prep.nai_backgrounds
    bgo_bkgd = prep.bgo_background

    bb_edges = blocks.edges
    if len(bb_edges) < 3:
        raise ValueError("Bayesian Blocks must provide at least 3 edges to define a burst interval.")

    src_start = bb_edges[1] - 0.5
    src_stop = bb_edges[-2] + 0.5
    bin_rate = blocks.dt

    nai_bkgds = GbmTte.merge(nai_bkgds, force_unique=True)
    nai_bkgd_phaii = nai_bkgds.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
    nai_src_range = _build_source_exclusion_range(nai_bkgd_phaii, src_start, src_stop)

    nai_saved_order = _saved_order_for_background_fit(cfg, "nai")

    if nai_saved_order is not None:
        print(f"Using saved NaI background polynomial order: {nai_saved_order}")
        nai_orders = [nai_saved_order]
    else:
        nai_orders = orders

    nai_fit_results = _fit_orders_and_cache(
        nai_bkgd_phaii,
        time_ranges=nai_src_range,
        orders=nai_orders,
    )
    _print_fit_diagnostics("NaI", nai_fit_results)
    nai_summary = _summarize_detector_fit(
        "NaI",
        nai_fit_results,
        cfg.nai_emin,
        cfg.nai_emax,
        alpha,
    )

    bgo_saved_order = None
    bgo_summary = None
    if bgo_bkgd is not None:
        bgo_bkgd_phaii = bgo_bkgd.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
        bgo_src_range = _build_source_exclusion_range(bgo_bkgd_phaii, src_start, src_stop)

        bgo_saved_order = _saved_order_for_background_fit(cfg, "bgo")

        if bgo_saved_order is not None:
            print(f"Using saved BGO background polynomial order: {bgo_saved_order}")
            bgo_orders = [bgo_saved_order]
        else:
            bgo_orders = orders


        bgo_fit_results = _fit_orders_and_cache(
            bgo_bkgd_phaii,
            time_ranges=bgo_src_range,
            orders=bgo_orders,
        )
        _print_fit_diagnostics("BGO", bgo_fit_results)
        bgo_summary = _summarize_detector_fit(
            "BGO",
            bgo_fit_results,
            cfg.bgo_emin,
            cfg.bgo_emax,
            alpha,
        )
    else:
        print("No BGO background provided; skipping BGO background fitting.")

    result = BackgroundFitResult(
        nai=nai_summary,
        bgo=bgo_summary,
    )

    used_saved_orders = (
        nai_saved_order is not None
        and (bgo_bkgd is None or bgo_saved_order is not None)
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
            nai_src_range,
            bgo_src_range if bgo_summary is not None else None,
        )

    return result


