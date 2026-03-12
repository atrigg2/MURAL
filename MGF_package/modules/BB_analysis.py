from dataclasses import dataclass
from typing import List
from astropy.stats import bayesian_blocks
import matplotlib.pyplot as plt
from gdt.core.binning.unbinned import bin_by_time

@dataclass
class BBResult:
    edges: List[float]
    rates: List[float]
    counts: List[float]
    p0: float
    dt: float

def run(session, p0: float = 0.05, dt: float = 0.002, do_plot: bool = True) -> BBResult:
    prep = session['prep']
    
    tte_merge = prep.merged_tte
    t = tte_merge.data.times

    bb_phaii = tte_merge.to_phaii(bin_by_time, dt, time_ref=0.0)
    edges = bayesian_blocks(t, fitness="events", p0=p0)

    print("\nBayesian Block edges:")
    for i, edge in enumerate(edges):
        print(f"  edge[{i}] = {edge:.6f}")

    rates = []
    counts = []

    for j in range(len(edges) - 1):
        lc = bb_phaii.to_lightcurve(time_range=(edges[j], edges[j + 1]))
        sum_cnts = lc.counts.sum()
        sum_exps = lc.exposure.sum()
        rates.append(sum_cnts / sum_exps if sum_exps > 0 else 0.0)
        counts.append(sum_cnts)

    return BBResult(
        edges=list(edges),
        rates=rates,
        counts=counts,
        p0=p0,
        dt=dt,
    )