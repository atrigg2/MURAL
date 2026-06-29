from dataclasses import dataclass
from typing import List
from astropy.stats import bayesian_blocks
import matplotlib.pyplot as plt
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
class BBResult:
    edges: List[float]
    rates: List[float]
    counts: List[float]
    p0: float
    dt: float


def _get_default(config, keys, fallback):
    value = config

    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return fallback

        value = value[key]

    if value is None:
        return fallback

    return value


def run(session, p0: float = 0.05, dt: float = 0.002, do_plot: bool = True) -> BBResult:
    prep = session['prep']

    timing_config = load_burst_timing_config(prep.config.burst_dir)

    if timing_config is None:
        print("No burst timing YAML found; using first-run timing values.")
        timing_config = {}
    else:
        print(f"Loaded burst timing config: {burst_timing_config_path(prep.config.burst_dir)}")

    p0 = float(_get_default(timing_config, ["bayesian_blocks", "tte", "p0"], p0))
    dt = float(_get_default(timing_config, ["bayesian_blocks", "tte", "dt"], dt))
    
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

    result = BBResult(
        edges=list(edges),
        rates=rates,
        counts=counts,
        p0=p0,
        dt=dt,
    )

    timing_config["bayesian_blocks"] = timing_config.get("bayesian_blocks", {})
    timing_config["bayesian_blocks"]["tte"] = {
        "p0": result.p0,
        "dt": result.dt,
    }

    save_burst_timing_config(prep.config.burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(prep.config.burst_dir)}")

    return result