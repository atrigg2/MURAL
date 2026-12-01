"""Run detector-resolved Bayesian-Blocks timing analysis.

Energy-selected source events from the prepared timing detectors are binned
on a common trigger-relative grid and their counts are summed. Astropy
computes the block boundaries using the Events prior derived from the total
unbinned event count. GDT supplies individual-detector exposures from
full-energy TTE so deadtime is retained, including events outside the source
energy band. Native block rates are total counts divided by total detector
exposure; they are not summed individual-detector count rates. The latter
normalization is calculated separately by the light-curve plotting module.

The timing YAML stores the effective BB settings and event-source metadata.
The returned BBResult supplies the boundaries for downstream analyses.
"""

from dataclasses import dataclass
from typing import List, Optional
import numpy as np
import sys
import threading
import time

from astropy.stats import bayesian_blocks, Events
from gdt.core.binning.unbinned import bin_by_edges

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
        rates (list[float]): Total counts divided by summed detector exposure
            in each block, in counts/s (exposure-weighted detector rate).
        counts (list[float]): Total energy-selected timing-detector counts
            in each block.
        p0 (float): Bayesian-Blocks false-alarm probability.
        dt (float): Time-bin width in seconds used for the binned
            Bayesian-Blocks input.
        duration_edges (list[float] or None): Timing-detector block boundaries
            for duration measurements, in trigger-relative seconds. Native
            results contain the complete edge list, including exterior blocks.
        event_source (str): Detector-resolved or legacy merged-stream provenance.
    """

    edges: List[float]
    rates: List[float]
    counts: List[float]
    p0: float
    dt: float
    duration_edges: Optional[List[float]] = None
    event_source: str = "legacy_merged"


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
        session (dict): Shared analysis state containing ``prep`` with paired
            energy-selected source TTE and full-energy background TTE for
            each timing detector.
        p0 (float, optional): Bayesian-Blocks false-alarm probability. Default
            is 0.05; a saved timing configuration takes precedence.
        dt (float, optional): Fine-grid width in seconds for the binned
            Bayesian-Blocks input. Default is 0.002 s; a saved timing
            configuration takes precedence. Block counts and exposures are measured on the
            resulting variable-width intervals.
        do_plot (bool, optional): Reserved plotting option, currently unused.
            Default is True.

    Returns:
        (:class:`~mural.BB_analysis.BBResult`): Block edges, native rates,
            counts, dedicated duration edges,
            event-source provenance, and effective timing settings.

    Raises:
        ValueError: Invalid dt or p0.
        RuntimeError: Missing or inconsistent detector streams, invalid grid,
            unconserved counts, or invalid block boundaries or exposures.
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


    timing_detectors = prep.timing_detectors
    sources = [det.source_tte for det in timing_detectors]
    backgrounds = [det.background_tte for det in timing_detectors]
    if not sources:
        raise RuntimeError("BB requires at least one timing detector")
    if not np.isfinite(dt) or dt <= 0 or not (0 < p0 < 1):
        raise ValueError("BB requires dt > 0 and 0 < p0 < 1")

    times_by_detector = []
    names = set()
    for det, source, background in zip(timing_detectors, sources, backgrounds):
        name = det.spec.name.lower()
        source_name = str(source.detector() if callable(source.detector)
                          else source.detector).lower()
        other = str(background.detector() if callable(background.detector)
                    else background.detector).lower()
        if name != source_name or name != other or name in names:
            raise RuntimeError("BB timing source/background detector mismatch")
        names.add(name)
        times = np.asarray(source.data.times, dtype=float)
        if times.ndim != 1 or not np.all(np.isfinite(times)):
            raise RuntimeError("BB invalid detector event times")
        times_by_detector.append(times)

    populated = [t for t in times_by_detector if t.size]
    if not populated:
        raise RuntimeError("BB has no selected NaI events")

    n_events = sum(t.size for t in times_by_detector)
    first = int(np.floor(min(t.min() for t in populated) / dt))
    last = int(np.floor(max(t.max() for t in populated) / dt)) + 1
    if not 2 <= last - first <= 1_000_000:
        raise RuntimeError("BB fine-grid bin count out of range")

    grid = np.arange(first, last + 1, dtype=np.int64) * dt
    bb_counts = np.zeros(last - first, dtype=np.int64)
    for times in times_by_detector:
        bb_counts += np.histogram(times, bins=grid)[0]

    if int(bb_counts.sum()) != n_events:
        raise RuntimeError("BB lost events during detector binning")

    bb_times = (grid[:-1] + grid[1:]) / 2
    unbinned_ncp_prior = Events(p0=p0).compute_ncp_prior(n_events)

    edges = _bayesian_blocks_with_progress(
        bb_times,
        bb_counts,
        unbinned_ncp_prior,
    )


    edges = np.asarray(edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2:
        raise RuntimeError("BB did not return a valid interval")

    # BB operates on bin centers; use complete endpoint bins.
    edges[0], edges[-1] = grid[0], grid[-1]
    if not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0):
        raise RuntimeError("BB edges are not increasing")

    block_counts = np.zeros(len(edges) - 1, dtype=np.int64)
    block_exposure = np.zeros(len(edges) - 1, dtype=float)

    for times, background in zip(times_by_detector, backgrounds):
        block_counts += np.histogram(times, bins=edges)[0]

        # Full-energy detector TTE retains all relevant deadtime.
        phaii = background.to_phaii(bin_by_edges, edges)
        exposure = np.asarray(phaii.data.exposure, dtype=float)
        lo = np.asarray(phaii.data.tstart, dtype=float)
        hi = np.asarray(phaii.data.tstop, dtype=float)

        if (exposure.shape != block_exposure.shape
                or lo.shape != block_exposure.shape
                or hi.shape != block_exposure.shape
                or not np.allclose(lo, edges[:-1], atol=1e-9, rtol=0)
                or not np.allclose(hi, edges[1:], atol=1e-9, rtol=0)
                or not np.all(np.isfinite(exposure))
                or np.any(exposure < 0)
                or np.any(exposure > np.diff(edges) + 1e-8)):
            raise RuntimeError("BB invalid detector exposure")

        block_exposure += exposure

    if int(block_counts.sum()) != n_events:
        raise RuntimeError("BB block counts do not conserve photons")
    if np.any(block_exposure <= 0):
        raise RuntimeError("BB has nonpositive summed detector exposure")

    counts = block_counts.astype(int).tolist()
    rates = (block_counts / block_exposure).tolist()

    print("\nBayesian Block edges:")
    for i, edge in enumerate(edges):
        print(f"  edge[{i}] = {edge:.6f}")
    print(f"BB timing-detector events: {n_events}; detectors: {len(sources)}")

    timing_groups = {det.spec.background_group for det in timing_detectors}
    source_label = (
        "nai_detector_resolved" if timing_groups == {"nai"}
        else "detector_resolved"
    )
    result = BBResult(
        edges=list(edges),
        rates=rates,
        counts=counts,
        p0=p0,
        dt=dt,
        duration_edges=list(edges),
        event_source=source_label,
    )

    # Preserve other timing sections while recording the exact TTE Bayesian-
    # Blocks settings needed to reproduce this result.
    timing_config["bayesian_blocks"] = timing_config.get("bayesian_blocks", {})
    timing_config["bayesian_blocks"]["tte"] = {
        "p0": result.p0,
        "dt": result.dt,
        "event_source": result.event_source,
        "source_events": int(n_events),
    }

    save_burst_timing_config(prep.config.burst_dir, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(prep.config.burst_dir)}")

    return result
