"""Run Bayesian-Blocks timing analysis on merged Fermi GBM TTE data.

This module bins the merged event stream at a configurable time resolution,
computes Bayesian-Block edges from the resulting event counts using a
change-point prior derived from the original unbinned event population,
measures the count rate and total counts in each block, and persists the
timing settings used by downstream duration, background, and plotting
analyses.
"""

from dataclasses import dataclass
from typing import List
import sys
import threading
import time

from astropy.stats import bayesian_blocks, Events
from gdt.core.binning.unbinned import bin_by_time

from .config_loader import (
    load_burst_timing_config,
    save_burst_timing_config,
    burst_timing_config_path,
)

@dataclass
class BBResult:

    """Bayesian-Blocks timing products for one burst.

    Attributes:
        edges (list[float]): Bayesian-Block boundaries in seconds relative to
            trigger time.
        rates (list[float]): Mean count rate in each block.
        counts (list[float]): Total counts in each block.
        p0 (float): Bayesian-Blocks false-alarm probability.
        dt (float): Time-bin width in seconds used for the binned
            Bayesian-Blocks input and for measuring block rates.
    """

    edges: List[float]
    rates: List[float]
    counts: List[float]
    p0: float
    dt: float


def _get_default(config, keys, fallback):

    """Retrieve a nested timing setting with a fallback.

    Args:
        config (dict): Timing-configuration mapping to search.
        keys: Ordered keys describing the nested lookup path.
        fallback: Value returned when the path is missing or resolves to
            ``None``.

    Returns:
        The configured value when available; otherwise ``fallback``.
    """

    value = config

    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return fallback

        value = value[key]

    if value is None:
        return fallback

    return value


def _bayesian_blocks_with_progress(times, counts, ncp_prior):

    """Run binned-event Bayesian Blocks with a terminal progress indicator.

    Args:
        times: Time-bin centers in seconds relative to trigger time.
        counts: Integer event counts in each time bin.
        ncp_prior (float): Change-point prior derived from the original
            unbinned event count.

    Returns:
        numpy.ndarray: Bayesian-Block edge times.
    """

    if not sys.stdout.isatty():
        print("Running Bayesian Blocks...")
        return bayesian_blocks(
            times,
            x=counts,
            fitness="events",
            ncp_prior=ncp_prior,
        )

    width = 24
    segment_width = 5
    stop_event = threading.Event()
    start_time = time.monotonic()

    def animate():
        position = 0
        direction = 1

        while not stop_event.wait(0.1):
            bar = [" "] * width

            for i in range(position, position + segment_width):
                bar[i] = "="

            elapsed = time.monotonic() - start_time

            sys.stdout.write(
                f"\rBayesian Blocks: [{''.join(bar)}] {elapsed:.1f} s"
            )
            sys.stdout.flush()

            if position >= width - segment_width:
                direction = -1
            elif position <= 0:
                direction = 1

            position += direction

    progress_thread = threading.Thread(
        target=animate,
        daemon=True,
    )
    progress_thread.start()

    succeeded = False

    try:
        edges = bayesian_blocks(
            times,
            x=counts,
            fitness="events",
            ncp_prior=ncp_prior,
        )
        succeeded = True
        return edges
    finally:
        stop_event.set()
        progress_thread.join()

        elapsed = time.monotonic() - start_time

        if succeeded:
            bar = "=" * width
            status = "done"
        else:
            bar = " " * width
            status = "failed"

        sys.stdout.write(
            f"\rBayesian Blocks: [{bar}] {status} ({elapsed:.1f} s)\n"
        )
        sys.stdout.flush()


def run(session, p0: float = 0.05, dt: float = 0.002, do_plot: bool = True) -> BBResult:

    """Compute Bayesian Blocks for the prepared burst event stream.

    Args:
        session (dict): Shared analysis state containing a ``prep`` result with
            merged source TTE data.
        p0 (float): Default Bayesian-Blocks false-alarm probability. A saved
            timing configuration takes precedence when available.
        dt (float): Default time-bin width in seconds used to construct the
            binned Bayesian-Blocks input and to measure each block's rate
            and counts.
        do_plot (bool): Reserved plotting option; currently unused.

    Returns:
        BBResult: Block edges, rates, counts, and effective timing settings.
    """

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

    # Bin the merged event stream at the configured timing resolution before
    # running Bayesian Blocks. This substantially reduces the computational
    # cost relative to operating directly on every individual event time.
    bb_phaii = tte_merge.to_phaii(
        bin_by_time,
        dt,
        time_ref=0.0,
    )
    bb_lc = bb_phaii.to_lightcurve()

    bb_times = 0.5 * (bb_lc.lo_edges + bb_lc.hi_edges)
    bb_counts = bb_lc.counts.astype(int)

    # Preserve the change-point penalty corresponding to the original
    # unbinned event population even though the Bayesian-Blocks optimization
    # is performed on the binned event counts.
    unbinned_ncp_prior = Events(p0=p0).compute_ncp_prior(len(t))

    edges = _bayesian_blocks_with_progress(
        bb_times,
        bb_counts,
        unbinned_ncp_prior,
    )

    print("\nBayesian Block edges:")
    for i, edge in enumerate(edges):
        print(f"  edge[{i}] = {edge:.6f}")

    rates = []
    counts = []

    # Normalize block counts by recorded exposure rather than wall-clock width
    # so detector dead time is reflected in the reported count rates.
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

    # Preserve other timing sections while recording the exact TTE Bayesian-
    # Blocks settings needed to reproduce this result.
    timing_config["bayesian_blocks"] = timing_config.get("bayesian_blocks", {})
    timing_config["bayesian_blocks"]["tte"] = {
        "p0": result.p0,
        "dt": result.dt,
    }

    save_burst_timing_config(prep.config.burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(prep.config.burst_dir)}")

    return result