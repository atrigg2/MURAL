from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.fitter import BackgroundRates
from gdt.core.background.binned import Polynomial
from gdt.core.binning.unbinned import bin_by_time

from gdt.missions.fermi.gbm.tte import GbmTte
from scipy.stats import f as f_dist

import numpy as np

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
    best_idx = 0  # start at lowest order

    for i in range(len(orders) - 1):
        # low = i, high = i+1
        chi2_L, dof_L = chi2[i], dof[i]
        chi2_H, dof_H = chi2[i + 1], dof[i + 1]

        dfn = dof_L - dof_H  # numerator dof (should be > 0)
        dfd = dof_H          # denominator dof

        if dfn <= 0:
            # Something inconsistent about dof ordering; stop safely
            results.append({
                "compare": f"{orders[i]} vs {orders[i+1]}",
                "F": np.nan, "p": np.nan,
                "note": "Non-positive dof difference; cannot F-test"
            })
            break

        # F statistic
        F = ((chi2_L - chi2_H) / dfn) / (chi2_H / dfd)

        # Numerical safety: if chi2 got worse or identical, F can be <= 0
        if F <= 0 or not np.isfinite(F):
            p = 1.0
        else:
            p = 1.0 - f_dist.cdf(F, dfn, dfd)

        results.append({
            "compare": f"{orders[i]} vs {orders[i+1]}",
            "F": float(F),
            "p": float(p),
            "dfn": float(dfn),
            "dfd": float(dfd),
        })

        # Decision: if significant improvement, accept higher order and continue
        if p < alpha:
            best_idx = i + 1
        else:
            break

    return orders[best_idx], results


def run(session):
    prep = session['prep']
    blocks = session['bb_result']

    nai_bkgds = prep.nai_backgrounds
    bgo_bkgd = prep.bgo_background

    bb_edges = blocks.edges
    src_start = bb_edges[1] - 0.5
    src_stop  = bb_edges[-2] + 0.5
    bin_rate = blocks.dt

    nai_bkgds = GbmTte.merge(nai_bkgds, force_unique=True)
    nai_bkgd_phaii = nai_bkgds.to_phaii(bin_by_time, bin_rate, time_ref=0.0)
    bgo_bkgd_phaii = bgo_bkgd.to_phaii(bin_by_time, bin_rate, time_ref=0.0)

    src_range = [(nai_bkgd_phaii.data.tstart[0], src_start), (src_stop, nai_bkgd_phaii.data.tstop[-1])]
    backfitter_nai = BackgroundFitter.from_phaii(nai_bkgd_phaii, Polynomial, time_ranges=src_range)
    backfitter_bgo = BackgroundFitter.from_phaii(bgo_bkgd_phaii, Polynomial, time_ranges=src_range)

    orders = [0, 1, 2, 3, 4]

    nai_stats = []
    nai_dofs = []

    bgo_stats = []
    bgo_dofs = []

    for order in orders:
        backfitter_nai.fit(order=order)
        stat_name_nai = backfitter_nai.statistic_name
        nai_stats.append(backfitter_nai.statistic.sum())
        nai_dofs.append(backfitter_nai.dof.sum())

        backfitter_bgo.fit(order=order)
        stat_name_bgo = backfitter_bgo.statistic_name
        bgo_stats.append(backfitter_bgo.statistic.sum())
        bgo_dofs.append(backfitter_bgo.dof.sum())

        print("NaI", order, stat_name_nai, nai_stats[-1], nai_dofs[-1])
        print("BGO", order, stat_name_bgo, bgo_stats[-1], bgo_dofs[-1])

    best_nai, nai_ft = choose_poly_order_f_test(orders, nai_stats, nai_dofs, alpha=0.05)
    best_bgo, bgo_ft = choose_poly_order_f_test(orders, bgo_stats, bgo_dofs, alpha=0.05)

    print("Best NaI order:", best_nai)
    print("Best BGO order:", best_bgo)

    backfitter_nai.fit(order=best_nai)
    backfitter_bgo.fit(order=best_bgo)

    bkgd_nai = backfitter_nai.interpolate_bins(
        nai_bkgd_phaii.data.tstart,
        nai_bkgd_phaii.data.tstop
    
    )
    bkgd_bgo = backfitter_bgo.interpolate_bins(
        bgo_bkgd_phaii.data.tstart,
        bgo_bkgd_phaii.data.tstop
    )

    return bkgd_nai, bkgd_bgo