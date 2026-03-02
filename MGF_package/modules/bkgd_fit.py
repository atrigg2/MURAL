from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.fitter import BackgroundRates
from gdt.core.background.binned import Polynomial
from gdt.core.binning.unbinned import bin_by_time

from gdt.missions.fermi.gbm.tte import GbmTte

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
    results = []

    for order in orders:
        backfitter_nai.fit(order=order)
        backfitter_bgo.fit(order=order)

        stat_name = backfitter_nai.statistic_name
        total_stat = backfitter_nai.statistic.sum()
        total_dof = backfitter_nai.dof.sum()

        results.append((order, stat_name, total_stat, total_dof))
        print(order, stat_name, total_stat, total_dof)

    return 0