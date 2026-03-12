from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import f as f_dist

from gdt.core.background.binned import Polynomial
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.fitter import BackgroundRates
from gdt.core.binning.unbinned import bin_by_time
from gdt.missions.fermi.gbm.tte import GbmTte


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

    nai_fit_results = _fit_orders_and_cache(
        nai_bkgd_phaii,
        time_ranges=nai_src_range,
        orders=orders,
    )
    _print_fit_diagnostics("NaI", nai_fit_results)
    nai_summary = _summarize_detector_fit(
        "NaI",
        nai_fit_results,
        cfg.nai_emin,
        cfg.nai_emax,
        alpha,
    )

    bgo_summary = None
    if bgo_bkgd is not None:
        bgo_bkgd_phaii = bgo_bkgd.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
        bgo_src_range = _build_source_exclusion_range(bgo_bkgd_phaii, src_start, src_stop)

        bgo_fit_results = _fit_orders_and_cache(
            bgo_bkgd_phaii,
            time_ranges=bgo_src_range,
            orders=orders,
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

    return BackgroundFitResult(
        nai=nai_summary,
        bgo=bgo_summary,
    )