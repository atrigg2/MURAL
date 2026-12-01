"""Localize Fermi GBM triggers and select detectors for analysis.

This module derives source and background intervals from TRIGDAT data, runs
the legacy Direction of Location localization, converts localization results
into detector selections, saves diagnostic sky maps, and persists timing and
localization settings for later pipeline stages.
"""

from pathlib import Path
import glob

import numpy as np
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.stats import bayesian_blocks

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from gdt.core.phaii import Phaii
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.binned import Polynomial
from gdt.core.background.primitives import BackgroundRates
from gdt.core.plot.sky import EquatorialPlot
from gdt.missions.fermi.gbm.trigdat import Trigdat
from gdt.missions.fermi.gbm.detectors import GbmDetectors
from gdt.missions.fermi.time import Time
from gdt.missions.fermi.gbm.localization import Chi2Grid, GbmHealPix
from gdt.missions.fermi.gbm.localization import hitl_model
from gdt.missions.fermi.gbm.localization.dol.legacy_dol import legacy_DoL, legacy_dtorad
from gdt.missions.fermi.gbm.localization.dol import legacy_spectral_models

from .config_loader import (
    load_burst_timing_config,
    save_burst_timing_config,
    burst_timing_config_path,
    burst_output_dir_from_data_dir,
)


DET_IDS = [
    'n0', 'n1', 'n2', 'n3', 'n4', 'n5', 'n6',
    'n7', 'n8', 'n9', 'na', 'nb', 'b0', 'b1'
]


def _load_trigdat(trigger_directory):

    """Open the most recent TRIGDAT file in a burst directory.

    Args:
        trigger_directory (str or pathlib.Path): Directory containing one or
            more TRIGDAT files.

    Returns:
        (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened TRIGDAT data object.

    Raises:
        FileNotFoundError: If no matching TRIGDAT file is present.
    """

    trigger_directory = Path(trigger_directory)
    trigdat_files = sorted(trigger_directory.glob('*trigdat*'))

    if not trigdat_files:
        raise FileNotFoundError(f'No trigdat file found in {trigger_directory}')

    trigdat_file = trigdat_files[-1]
    print(f'Using trigdat file: {trigdat_file}')

    return Trigdat.open(trigdat_file)


def _make_edges(s0, s1, bin_sec):

    """Construct time-bin edges within a requested interval.

    Args:
        s0 (float): Interval start time in seconds.
        s1 (float): Interval stop time in seconds.
        bin_sec (float): Requested bin width in seconds.

    Returns:
        numpy.ndarray: Monotonically increasing bin edges containing at least
            one bin, even when the requested interval is shorter than
            ``bin_sec`` or has non-positive duration.
    """

    s0, s1 = float(s0), float(s1)

    if s1 <= s0:
        return np.array([s0, s0 + bin_sec])

    n = int(np.floor((s1 - s0) / bin_sec))

    if n < 1:
        return np.array([s0, min(s1, s0 + bin_sec)])

    edges = s0 + np.arange(n + 1) * bin_sec
    edges[-1] = min(edges[-1], s1)

    return edges


def _fix_intervals_for_lc(lc, intervals, bin_sec):

    """Clip background intervals to the available light-curve range.

    Args:
        lc (object): Light curve providing low and high time-bin edges.
        intervals (iterable): Background intervals given as ``(start, stop)`` pairs in
            seconds.
        bin_sec (float): Minimum allowed interval width in seconds.

    Returns:
        list[list[float]]: Valid intervals clipped to the light-curve bounds
            and expanded, where possible, to span at least one time bin.
    """

    lo = np.asarray(lc.lo_edges, float)
    hi = np.asarray(lc.hi_edges, float)

    tmin = float(lo[0])
    tmax = float(hi[-1])

    out = []

    for a, b in intervals:
        a = float(a)
        b = float(b)

        a = max(a, tmin)
        b = min(b, tmax)

        if b - a < bin_sec:
            mid = 0.5 * (a + b)
            a = max(tmin, mid - 0.5 * bin_sec)
            b = min(tmax, mid + 0.5 * bin_sec)

        if b > a:
            out.append([a, b])

    return out


def _ensure_finite(mrates, brates, eps=1e-6):

    """Sanitize measured and background rates before DoL localization.

    Args:
        mrates (numpy.ndarray): Measured detector rates.
        brates (numpy.ndarray): Estimated background detector rates.
        eps (float, optional): Positive floor applied to invalid or non-positive
            background rates. Default is 1e-6.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Finite, non-negative measured
            rates and strictly positive background rates as ``float32`` arrays.
    """

    mrates = np.asarray(mrates, dtype=np.float32)
    brates = np.asarray(brates, dtype=np.float32)

    mrates[~np.isfinite(mrates)] = 0.0
    mrates[mrates < 0] = 0.0

    bad = ~np.isfinite(brates) | (brates <= 0)
    if np.any(bad):
        brates[bad] = eps

    return mrates, brates


def _compute_rates(par_in, trigdat):

    """Compute measured and background rates for all GBM detectors.

    Args:
        par_in (dict): Localization settings containing source intervals,
            background intervals, timescale in seconds, and polynomial order.
        trigdat (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened
            TRIGDAT data.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Sanitized measured and background
            rate arrays ordered according to ``DET_IDS``.

    Note:
        One valid background interval uses its measured spectrum directly.
        Multiple intervals are merged and fit with a GDT polynomial, then
        integrated over the source intervals. A single requested interval
        sets the effective polynomial order to zero.
    """

    timescale = par_in['timescale'] * 1000.0
    background_intervals = par_in['background_intervals']
    polynomial_order = par_in['poly_order']
    bin_sec = timescale / 1000.0

    # Use order zero for one requested background interval, following the
    # existing localization policy. A single valid interval uses its spectrum.
    if len(background_intervals) == 1:
        polynomial_order = 0
        par_in['poly_order'] = 0

    mrates = {}
    brates = {}

    for det in DET_IDS:
        phaii_det = trigdat.to_phaii(det, timescale=timescale)

        mrates_list = [
            phaii_det.to_spectrum(time_range=s).rates
            for s in par_in['source_intervals']
        ]
        mrates[det] = np.sum(mrates_list, axis=0)

        lc_det = phaii_det.to_lightcurve()
        bg_fixed = _fix_intervals_for_lc(lc_det, background_intervals, bin_sec)

        if not bg_fixed:
            brates[det] = np.zeros_like(mrates[det], dtype=np.float32)
            continue

        # With one valid background interval, use its measured spectrum
        # directly; multiple intervals are required to fit a temporal model.
        if len(bg_fixed) == 1:
            brates[det] = phaii_det.to_spectrum(time_range=tuple(bg_fixed[0])).rates

        else:
            bkg_slices = [
                phaii_det.slice_time(time_ranges=b)
                for b in background_intervals
            ]

            phaii_det_back = Phaii.merge(bkg_slices)

            fitter = BackgroundFitter.from_phaii(phaii_det_back, Polynomial)
            fitter.fit(order=polynomial_order)

            back_rates_sum = 0.0

            for s0, s1 in par_in['source_intervals']:
                edges = _make_edges(s0, s1, bin_sec)

                if edges.size < 2:
                    continue

                left = edges[:-1]
                right = edges[1:]

                rate, rate_uncert = fitter._method.interpolate(left, right)

                exposure = np.array([
                    phaii_det_back.get_exposure((tstart, tstop))
                    for tstart, tstop in zip(left, right)
                ])

                back = BackgroundRates(
                    rate,
                    rate_uncert,
                    left,
                    right,
                    np.asarray(phaii_det_back.ebounds.low_edges(), dtype=float),
                    np.asarray(phaii_det_back.ebounds.high_edges(), dtype=float),
                    exposure=exposure,
                )

                # Preserve the time-by-channel shape expected by GDT when a
                # single interpolation bin collapses the uncertainty array.
                if back.count_uncertainty.ndim == 1:
                    back._count_uncertainty = back._count_uncertainty[np.newaxis, :]

                back_rates_sum += back.integrate_time(
                    tstart=left[0],
                    tstop=right[-1],
                ).rates

            brates[det] = back_rates_sum

    mrates_arr = np.array(list(mrates.values()), dtype=np.float32)
    brates_arr = np.array(list(brates.values()), dtype=np.float32)

    return _ensure_finite(mrates_arr, brates_arr)


def _get_spacecraft_info(trigdat, event_t0=0.0):

    """Retrieve spacecraft position and attitude at an event time.

    Args:
        trigdat (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened
            TRIGDAT data.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger. Default is 0.0.

    Returns:
        tuple: Spacecraft position in kilometers, quaternion components,
            spacecraft frame, and absolute event time.
    """

    event_met = float(trigdat.trigtime) + float(event_t0)
    event_time = Time(event_met, format='fermi')
    event_frame = trigdat.poshist.at(event_time)

    quat = np.array([
        event_frame.quaternion.x,
        event_frame.quaternion.y,
        event_frame.quaternion.z,
        event_frame.quaternion.w,
    ], dtype=np.float64)

    scpos = event_frame.obsgeoloc.get_xyz().to_value(u.km)

    return scpos, quat, event_frame, event_time


def _propose_background_intervals_from_bb(
    bb_edges,
    block_scores,
    peak_block_idx,
    source_interval,
    timescale,
    min_duration=5.0,
    max_duration=20.0,
):

    """Propose nearby quiet background intervals from Bayesian Blocks.

    Args:
        bb_edges (numpy.ndarray): Bayesian-Block edges in seconds.
        block_scores (numpy.ndarray): Representative rate for each Bayesian Block.
        peak_block_idx (int): Index of the block selected as the source.
        source_interval (tuple[float, float]): Source start and stop times in
            seconds.
        timescale (float): TRIGDAT bin width in seconds.
        min_duration (float, optional): Minimum background duration in
            seconds. Default is 5.0.
        max_duration (float, optional): Maximum background duration in
            seconds. Default is 20.0.

    Returns:
        dict: Proposed pre- and post-source intervals together with the
            estimated baseline rate, quiet-rate threshold, and guard time.
    """

    source_start, source_stop = source_interval
    source_start = float(source_start)
    source_stop = float(source_stop)

    block_scores = np.asarray(block_scores, dtype=float)

    guard_time = max(4.0 * timescale, 0.256)
    guard_start = source_start - guard_time
    guard_stop = source_stop + guard_time

    # Exclude every Bayesian Block that overlaps the protected source region
    # when estimating the quiet-background rate.  This prevents the burst or
    # immediately adjacent emission from biasing the background threshold.
    excluded_block_indices = [
        idx
        for idx in range(len(block_scores))
        if (
            float(bb_edges[idx + 1]) > guard_start
            and float(bb_edges[idx]) < guard_stop
        )
    ]

    if not excluded_block_indices:
        excluded_block_indices = [int(peak_block_idx)]

    background_mask = np.ones(len(block_scores), dtype=bool)
    background_mask[excluded_block_indices] = False

    non_source_scores = block_scores[background_mask]
    non_source_scores = non_source_scores[np.isfinite(non_source_scores)]

    if non_source_scores.size == 0:
        raise RuntimeError(
            'No non-source Bayesian Blocks available for background selection.'
        )

    baseline = float(np.nanmedian(non_source_scores))
    mad = float(np.nanmedian(np.abs(non_source_scores - baseline)))

    if mad > 0:
        rate_limit = baseline + 3.0 * mad
    else:
        rate_limit = baseline * 1.25

    def choose_interval(candidate_indices, side):
        for idx in candidate_indices:
            start = float(bb_edges[idx])
            stop = float(bb_edges[idx + 1])
            rate = float(block_scores[idx])

            if not np.isfinite(rate) or rate > rate_limit:
                continue

            if side == 'before':
                stop = min(stop, source_start - guard_time)

                if stop - start < min_duration:
                    continue

                start = max(start, stop - max_duration)

            else:
                start = max(start, source_stop + guard_time)

                if stop - start < min_duration:
                    continue

                stop = min(stop, start + max_duration)

            if stop > start:
                return (start, stop)

        return None

    first_excluded_idx = min(excluded_block_indices)
    last_excluded_idx = max(excluded_block_indices)

    pre_interval = choose_interval(
        range(first_excluded_idx - 1, -1, -1),
        side='before',
    )

    post_interval = choose_interval(
        range(last_excluded_idx + 1, len(block_scores)),
        side='after',
    )

    background_intervals = []

    if pre_interval is not None:
        background_intervals.append(pre_interval)

    if post_interval is not None:
        background_intervals.append(post_interval)

    return {
        'background_intervals': background_intervals,
        'baseline_rate': baseline,
        'rate_limit': rate_limit,
        'guard_time': guard_time,
    }


def _derive_source_intervals_from_trigdat_bb(
    trigdat,
    timescale=0.064,
    channels_selection='standard',
    p0=0.05,
    source_interval=None,
):

    """Derive preliminary source and background intervals from TRIGDAT data.

    Args:
        trigdat (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened
            TRIGDAT data.
        timescale (float, optional): Light-curve bin width in seconds.
            Default is 0.064.
        channels_selection (str, optional): Energy-channel preset, either
            ``"standard"`` or ``"low"``. Default is ``standard``.
        p0 (float, optional): False-alarm probability used by Bayesian Blocks.
            Default is 0.05.
        source_interval (tuple[float, float], optional): Fixed source
            interval in seconds relative to trigger time. When provided,
            Bayesian Blocks are used only to select suitable background around
            this interval; the source interval itself is not changed.
            Default is None.

    Returns:
        tuple[list[tuple[float, float]], list[tuple[float, float]]]:
            A one-element source-interval list and the proposed background
            intervals, all in seconds relative to trigger time.

    Raises:
        ValueError: If ``channels_selection`` is unsupported.
        RuntimeError: If too few valid bins are available for Bayesian Blocks.

    Note:
        This preliminary TRIGDAT-based interval selection is separate from the
        later TTE-based Bayesian-Blocks analysis used by the main pipeline.
    """

    if channels_selection == 'standard':
        energy_range = (50.0, 300.0)
    elif channels_selection == 'low':
        energy_range = (8.0, 50.0)
    else:
        raise ValueError("channels_selection must be 'standard' or 'low'")

    nai_dets = DET_IDS[:12]

    summed_rates = None
    summed_var = None
    lo_edges = None
    hi_edges = None

    for det in nai_dets:
        phaii_det = trigdat.to_phaii(det, timescale=timescale * 1000.0)

        try:
            lc_det = phaii_det.to_lightcurve(energy_range=energy_range)
        except TypeError:
            print(
                'Warning: phaii.to_lightcurve() did not accept energy_range; '
                'using full-energy light curve for TRIGDAT BB source selection.'
            )
            lc_det = phaii_det.to_lightcurve()

        rates = np.asarray(lc_det.rates, dtype=float)

        lo = np.asarray(lc_det.lo_edges, dtype=float)
        hi = np.asarray(lc_det.hi_edges, dtype=float)
        exposure = hi - lo

        if hasattr(lc_det, 'rate_uncertainty'):
            rate_uncertainty = np.asarray(lc_det.rate_uncertainty, dtype=float)
        elif hasattr(lc_det, 'count_uncertainty'):
            count_uncertainty = np.asarray(lc_det.count_uncertainty, dtype=float)
            rate_uncertainty = count_uncertainty / exposure
        else:
            counts = np.maximum(rates * exposure, 1.0)
            rate_uncertainty = np.sqrt(counts) / exposure

        # Treat detector rate uncertainties as independent, so their variances
        # add when constructing the summed NaI light curve.
        if summed_rates is None:
            summed_rates = rates.copy()
            summed_var = rate_uncertainty ** 2
            lo_edges = lo
            hi_edges = hi
        else:
            summed_rates += rates
            summed_var += rate_uncertainty ** 2

    summed_uncertainty = np.sqrt(summed_var)
    centroids = 0.5 * (lo_edges + hi_edges)

    valid = (
        np.isfinite(centroids)
        & np.isfinite(summed_rates)
        & np.isfinite(summed_uncertainty)
        & (summed_uncertainty > 0)
    )

    if np.count_nonzero(valid) < 3:
        raise RuntimeError('Not enough valid TRIGDAT bins for Bayesian Blocks source selection.')

    bb_edges = bayesian_blocks(
        centroids[valid],
        x=summed_rates[valid],
        sigma=summed_uncertainty[valid],
        fitness='measures',
        p0=p0,
    )

    if len(bb_edges) >= 2:
        block_scores = []

        for start, stop in zip(bb_edges[:-1], bb_edges[1:]):
            in_block = (
                valid
                & (centroids >= start)
                & (centroids < stop)
            )

            if np.any(in_block):
                mean_rate = np.nanmean(summed_rates[in_block])
                block_scores.append(mean_rate)
            else:
                block_scores.append(-np.inf)

        block_scores = np.asarray(block_scores, dtype=float)

        if source_interval is None:
            # Preserve the original behavior when no fixed localization
            # interval was supplied.
            peak_block_idx = int(np.nanargmax(block_scores))
            source_start = float(bb_edges[peak_block_idx])
            source_stop = float(bb_edges[peak_block_idx + 1])

        else:
            # The catalog defines the localization source interval.  Bayesian
            # Blocks are used only to characterize the surrounding background.
            source_start = float(source_interval[0])
            source_stop = float(source_interval[1])

            overlapping_blocks = [
                idx
                for idx in range(len(block_scores))
                if (
                    float(bb_edges[idx + 1]) > source_start
                    and float(bb_edges[idx]) < source_stop
                )
            ]

            if not overlapping_blocks:
                raise RuntimeError(
                    "The fixed localization source interval does not overlap "
                    "any TRIGDAT Bayesian Block."
                )

            peak_block_idx = max(
                overlapping_blocks,
                key=lambda idx: block_scores[idx],
            )

    else:
        peak_idx = int(np.nanargmax(summed_rates))
        source_start = float(lo_edges[peak_idx])
        source_stop = float(hi_edges[peak_idx])

    if source_stop <= source_start:
        peak_idx = int(np.nanargmax(summed_rates))
        source_start = float(lo_edges[peak_idx])
        source_stop = float(hi_edges[peak_idx])

    source_interval = (source_start, source_stop)

    background_proposal = _propose_background_intervals_from_bb(
        bb_edges=bb_edges,
        block_scores=block_scores,
        peak_block_idx=peak_block_idx,
        source_interval=source_interval,
        timescale=timescale,
    )

    print('\nTRIGDAT Bayesian Blocks source selection:')
    print(f' BB edges: {bb_edges}')
    print(f' Source interval: ({source_start:.6f}, {source_stop:.6f}) s')

    print('\nProposed TRIGDAT background intervals:')
    print(f" Baseline rate: {background_proposal['baseline_rate']:.3f}")
    print(f" Quiet-rate limit: {background_proposal['rate_limit']:.3f}")
    print(f" Guard time: {background_proposal['guard_time']:.3f} s")

    for interval in background_proposal['background_intervals']:
        print(f' Background interval: ({interval[0]:.6f}, {interval[1]:.6f}) s')

    return (
        [(source_start, source_stop)],
        background_proposal['background_intervals'],
    )


def _select_energy_range(selection):

    """Map a localization channel preset to DoL channel and energy bounds.

    Args:
        selection (str): Channel preset, either ``"standard"`` or ``"low"``.

    Returns:
        tuple[numpy.ndarray, numpy.ndarray]: Selected channel-index range and
            the fixed TRIGDAT energy boundaries in keV.

    Raises:
        ValueError: If ``selection`` is unsupported.
    """

    if selection == 'standard':
        crange = np.array([3, 4], dtype=np.int32)
    elif selection == 'low':
        crange = np.array([1, 2], dtype=np.int32)
    else:
        raise ValueError("channels_selection must be 'standard' or 'low'")

    energies = np.array(
        [3.4, 10.0, 22.0, 44.0, 95.0, 300.0, 500.0, 800.0, 2000.0],
        dtype=np.float32,
    )

    return crange, energies


def _run_dol_localization(
    par_in,
    crange,
    mrates,
    brates,
    sc_pos,
    sc_quat,
    energies,
    trigdat,
    trigger_directory,
    event_t0=0.0,
):

    """Run the legacy Direction of Location calculation.

    Args:
        par_in (dict): Localization settings containing trigger number and
            source/background intervals.
        crange (numpy.ndarray): Selected TRIGDAT channel-index range.
        mrates (numpy.ndarray): Measured detector rates.
        brates (numpy.ndarray): Background detector rates.
        sc_pos (numpy.ndarray): Spacecraft position in kilometers.
        sc_quat (numpy.ndarray): Spacecraft attitude quaternion.
        energies (numpy.ndarray): TRIGDAT energy boundaries in keV.
        trigdat (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened
            TRIGDAT data.
        trigger_directory (str or pathlib.Path): Directory used for DoL output.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger. Default is 0.0.

    Returns:
        dict: Raw localization output returned by the legacy DoL evaluator.
    """

    sduration = sum([s[1] - s[0] for s in par_in['source_intervals']])
    bgduration = sduration
    fname = par_in['trigger_number']

    if np.array_equal(crange, [1, 2]):
        spec = [('Soft: ', legacy_spectral_models.band_soft)]
        locrates = [legacy_spectral_models.band_soft_5_50]
    else:
        spec = None
        locrates = None

    fra = np.float32(trigdat.fsw_locations[-1].location[0])
    fdec = np.float32(trigdat.fsw_locations[-1].location[1])
    event_met = float(trigdat.trigtime) + float(event_t0)
    sc_time = np.int64(event_met)
    scat_opt = np.int32(1)

    dol = legacy_DoL(spec=spec, locrates=locrates, verbose=False)

    return dol.eval(
        crange,
        mrates,
        brates,
        sduration,
        bgduration,
        sc_pos,
        sc_quat,
        energies,
        fra,
        fdec,
        sc_time,
        scat_opt,
        fname,
        str(trigger_directory),
    )


def _save_localization_map(
    trigger_directory,
    trigdat,
    trigger_number,
    output,
    sc_pos,
    sc_quat,
    event_t0=0.0,
):

    """Create and save a sky map from the DoL localization output.

    Args:
        trigger_directory (str or pathlib.Path): Burst-data directory containing
            the generated chi-square grid.
        trigdat (:class:`~gdt.missions.fermi.gbm.trigdat.Trigdat`): Opened
            TRIGDAT data.
        trigger_number (str): Nine-digit GBM trigger identifier.
        output (dict): Raw localization output from the legacy DoL evaluator.
        sc_pos (numpy.ndarray): Spacecraft position in kilometers.
        sc_quat (numpy.ndarray): Spacecraft attitude quaternion.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger. Default is 0.0.

    Returns:
        pathlib.Path | None: Saved localization-map path, or ``None`` when no
            chi-square grid file is available.
    """

    trigger_directory = Path(trigger_directory)
    burst_name = trigger_directory.parent.name

    chi2grid_files = sorted(
        trigger_directory.glob(f"chi2grid_bn{trigger_number}_*.dat")
    )

    if not chi2grid_files:
        print("Warning: no chi2grid file found; localization map was not saved.")
        return None

    chi2grid_file = chi2grid_files[-1]

    chi2grid = Chi2Grid.open(str(chi2grid_file))
    chi2grid.quaternion = sc_quat

    # Chi2Grid expects spacecraft position in meters, while
    # _get_spacecraft_info() returns kilometers.
    chi2grid.scpos = sc_pos * 1e3

    event_met = float(trigdat.trigtime) + float(event_t0)
    chi2grid.trigtime = event_met

    grb_loc = GbmHealPix.from_chi2grid(chi2grid, nside=1024)

    event_time = Time(event_met, format='fermi')
    grb_loc._frame = trigdat.poshist.at(event_time)
    grb_loc._quaternion = grb_loc._frame.quaternion
    grb_loc._scpos = grb_loc._frame.obsgeoloc

    grb_loc = GbmHealPix.from_data(
        grb_loc.prob,
        trigtime=event_met,
        quaternion=grb_loc._quaternion,
        scpos=grb_loc._scpos,
    )

    az = np.degrees(output['best']['az'])

    # Convolve the statistical DoL map with the GBM human-in-the-loop
    # systematic model before plotting the final localization probability.
    grb_loc = grb_loc.convolve(hitl_model, az)

    skyplot = EquatorialPlot()
    skyplot.add_localization(grb_loc, gradient=True)

    # Correct GDT's inverted Earth polygon when it closes around
    # the wrong celestial pole. This changes plotting only.
    earth_frame = grb_loc.frame

    earth_dec = float(
        np.asarray(earth_frame.geocenter.dec.deg).ravel()[0]
    )
    earth_radius = float(
        np.asarray(
            earth_frame.earth_angular_radius.to_value(u.deg)
        ).ravel()[0]
    )

    if earth_dec - earth_radius <= -90.0:
        expected_pole = -np.pi / 2
    elif earth_dec + earth_radius >= 90.0:
        expected_pole = np.pi / 2
    else:
        expected_pole = None

    if expected_pole is not None and skyplot.earth is not None:
        for patch in skyplot.earth.artists:
            if not (
                hasattr(patch, "get_xy")
                and hasattr(patch, "set_xy")
            ):
                continue

            vertices = patch.get_xy().copy()

            wrong_pole = np.isclose(
                vertices[:, 1],
                -expected_pole,
                atol=1e-6,
            )

            if np.count_nonzero(wrong_pole) == 2:
                vertices[wrong_pole, 1] = expected_pole
                patch.set_xy(vertices)

                print(
                    "Corrected GDT Earth polygon pole closure."
                )

    outdir = burst_output_dir_from_data_dir(trigger_directory) / "localization_plots"
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / f"{burst_name}_localization_map.png"

    skyplot.fig.savefig(outfile, dpi=300)
    plt.close(skyplot.fig)

    print(f"Saved localization map: {outfile}")

    return outfile


def _summarize_output(output):

    """Extract the primary localization quantities from raw DoL output.

    Args:
        output (dict): Raw localization output containing the best-fit result.

    Returns:
        dict: Best-fit right ascension, declination, error radius, zenith
            angle, normalized chi-square, and spectral-model index.
    """

    best = output['best']

    return {
        'ra': float(best['ra'] * legacy_dtorad),
        'dec': float(best['dec'] * legacy_dtorad),
        'err': float(best['err']),
        'zen': float(best['zen'] * legacy_dtorad),
        'nchi2': float(best['nchi2']),
        'model_rates': int(best['ispec']),
    }

def _select_detectors_from_localization(output, nai_max_angle=60.0):

    """Select NaI and BGO detectors from a DoL localization result.

    Args:
        output (dict): Raw DoL output containing detector-source angles.
        nai_max_angle (float, optional): Exclusive NaI incidence-angle limit
            in degrees. Default is 60.0.

    Returns:
        dict: Selected NaI detectors, their source angles, the chosen BGO
            detector, and the combined detector list.
    """

    det_angles = output['det_ang_best']
    det_angles_deg = np.asarray(det_angles, dtype=float) * legacy_dtorad

    nai_detectors = []
    nai_angles = {}

    for det, angle in zip(DET_IDS[:12], det_angles_deg[:12]):
        nai_angles[det] = float(angle)

        if angle < nai_max_angle:
            nai_detectors.append(det)

    bgo0_side = ['n0', 'n1', 'n2', 'n3', 'n4', 'n5']
    bgo1_side = ['n6', 'n7', 'n8', 'n9', 'na', 'nb']

    bgo0_count = sum(det in nai_detectors for det in bgo0_side)
    bgo1_count = sum(det in nai_detectors for det in bgo1_side)

    # Choose the BGO detector on the spacecraft side containing more selected
    # NaI detectors; ties favor b0 to keep the selection deterministic.
    bgo_detector = 'b0' if bgo0_count >= bgo1_count else 'b1'

    return {
        'nai_detectors': nai_detectors,
        'nai_angles': nai_angles,
        'bgo_detector': bgo_detector,
        'bgo_angles': {},
        'all_selected': nai_detectors + [bgo_detector],
    }


def select_detectors_from_radec(
    trigger_directory,
    ra,
    dec,
    error_radius=None,
    localization_source="catalog",
    nai_max_angle=60.0,
    event_t0=0.0,
):

    """Select GBM detectors from a known sky localization.

    Args:
        trigger_directory (str or pathlib.Path): Burst-data directory
            containing the TRIGDAT file.
        ra (float): Source right ascension in degrees.
        dec (float): Source declination in degrees.
        error_radius (float, optional): Localization uncertainty radius in
            degrees. Default is None.
        localization_source (str, optional): Coordinate-source label. Default
            is ``catalog``.
        nai_max_angle (float, optional): NaI incidence-angle limit in degrees.
            Default is 60.0.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger. Default is 0.0.

    Returns:
        dict: Localization summary, selected detector metadata, and the
            localization-source label.
    """

    trigger_directory = Path(trigger_directory)

    trigdat = _load_trigdat(trigger_directory)
    sc_pos, sc_quat, trigframe, trigtime = _get_spacecraft_info(
        trigdat,
        event_t0=event_t0,
    )

    source_coord = SkyCoord(
        ra=float(ra) * u.deg,
        dec=float(dec) * u.deg,
        frame="icrs",
    )

    source_coord_frame = source_coord.transform_to(trigframe)

    nai_detectors = []
    nai_angles = {}

    for det_name in DET_IDS[:12]:
        detector = GbmDetectors.from_str(det_name)
        detector_coord = detector.skycoord(trigframe)

        angle = detector_coord.separation(source_coord_frame).deg
        angle = float(np.ravel(angle)[0])

        nai_angles[det_name] = angle

        if angle < nai_max_angle:
            nai_detectors.append(det_name)

    bgo0_side = ['n0', 'n1', 'n2', 'n3', 'n4', 'n5']
    bgo1_side = ['n6', 'n7', 'n8', 'n9', 'na', 'nb']

    bgo0_count = sum(det in nai_detectors for det in bgo0_side)
    bgo1_count = sum(det in nai_detectors for det in bgo1_side)

    # Choose the BGO detector on the spacecraft side containing more selected
    # NaI detectors; ties favor b0 to keep the selection deterministic.
    bgo_detector = 'b0' if bgo0_count >= bgo1_count else 'b1'

    selected_detectors = {
        'nai_detectors': nai_detectors,
        'nai_angles': nai_angles,
        'bgo_detector': bgo_detector,
        'bgo_angles': {},
        'all_selected': nai_detectors + [bgo_detector],
    }

    summary = {
        'ra': float(ra),
        'dec': float(dec),
        'err': float(error_radius) if error_radius is not None else None,
        'localization_source': localization_source,
        'nai_max_angle': float(nai_max_angle),
    }

    print('\nDetector selection from RA/Dec localization:')
    print(f" RA:       {summary['ra']:.3f} deg")
    print(f" Dec:      {summary['dec']:.3f} deg")

    if summary['err'] is not None:
        print(f" Err:      {summary['err']:.3f} deg")

    print(f" Source:   {summary['localization_source']}")

    print('\nSelected detectors from RA/Dec localization:')
    print(f" NaI: {selected_detectors['nai_detectors']}")
    print(f" BGO: {selected_detectors['bgo_detector']}")

    return {
        'summary': summary,
        'selected_detectors': selected_detectors,
        'source': localization_source,
    }


def _intervals_to_yaml(intervals, ndigits=6):

    """Convert time intervals into a YAML-safe list representation.

    Args:
        intervals (iterable): Iterable of ``(start, stop)`` pairs in seconds, or ``None``.
        ndigits (int, optional): Decimal places per boundary. Default is 6.

    Returns:
        list[list[float]] | None: Rounded interval pairs suitable for YAML
            serialization, or ``None`` when no intervals are provided.
    """

    if intervals is None:
        return None

    return [
        [round(float(start), ndigits), round(float(stop), ndigits)]
        for start, stop in intervals
    ]


def _yaml_intervals_to_tuples(intervals):

    """Convert persisted interval lists back into numeric tuples.

    Args:
        intervals (iterable): YAML-loaded ``[start, stop]`` pairs, or ``None``.

    Returns:
        list[tuple[float, float]] | None: Time intervals in seconds, or
            ``None`` when no intervals are provided.
    """

    if intervals is None:
        return None

    return [
        (float(start), float(stop))
        for start, stop in intervals
    ]


def _load_saved_localization_settings(
    trigger_directory,
    timescale,
    poly_order,
    channels_selection,
):

    """Load previously saved localization timing settings.

    Args:
        trigger_directory (str or pathlib.Path): Burst-data directory associated
            with the timing configuration file.
        timescale (float): Default TRIGDAT bin width in seconds.
        poly_order (int): Default polynomial background order.
        channels_selection (str): Default localization channel preset.

    Returns:
        dict | None: Saved source and background intervals together with the
            effective timescale, polynomial order, and channel selection, or
            ``None`` when no complete localization configuration is available.
    """

    timing_config = load_burst_timing_config(trigger_directory)

    if timing_config is None:
        return None

    localization_config = timing_config.get("localization")

    if not isinstance(localization_config, dict):
        return None

    saved_channels = localization_config.get(
        "channels_selection", channels_selection
    )

    if saved_channels != channels_selection:
        return None

    saved_source_intervals = _yaml_intervals_to_tuples(
        localization_config.get("source_intervals")
    )
    saved_background_intervals = _yaml_intervals_to_tuples(
        localization_config.get("background_intervals")
    )

    if saved_source_intervals is None or saved_background_intervals is None:
        return None

    return {
        "source_intervals": saved_source_intervals,
        "background_intervals": saved_background_intervals,
        "timescale": float(localization_config.get("timescale", timescale)),
        "poly_order": int(localization_config.get("poly_order", poly_order)),
        "channels_selection": localization_config.get(
            "channels_selection",
            channels_selection,
        ),
    }


def _save_localization_timing_config(
    trigger_directory,
    source_intervals,
    background_intervals,
    timescale,
    poly_order,
    channels_selection,
    selected_detectors,
    localization_map,
):

    """Persist localization timing, detector selection, and map metadata.

    Args:
        trigger_directory (str or pathlib.Path): Burst-data directory associated
            with the timing configuration file.
        source_intervals (iterable): Source intervals in seconds relative to trigger time.
        background_intervals (iterable): Background intervals in seconds relative to
            trigger time.
        timescale (float): TRIGDAT bin width in seconds.
        poly_order (int): Polynomial background order.
        channels_selection (str): Localization channel preset.
        selected_detectors (dict): Selected NaI and BGO detector metadata.
        localization_map (str or pathlib.Path | None): Saved localization-map
            path, or ``None`` when no map was produced.
    """

    timing_config = load_burst_timing_config(trigger_directory)

    if timing_config is None:
        timing_config = {}

    timing_config["bayesian_blocks"] = timing_config.get("bayesian_blocks", {})
    timing_config["bayesian_blocks"]["trigdat"] = {
        "timescale": float(timescale),
        "p0": 0.05,
        "channels_selection": channels_selection,
    }

    timing_config["localization"] = {
        "source_intervals": _intervals_to_yaml(source_intervals),
        "background_intervals": _intervals_to_yaml(background_intervals),
        "timescale": float(timescale),
        "poly_order": int(poly_order),
        "channels_selection": channels_selection,
        "detector_selection": {
            "nai_max_angle": 60.0,
            "bgo_selection": "side_count",
            "selected_nai": selected_detectors["nai_detectors"],
            "selected_bgo": selected_detectors["bgo_detector"],
            "all_selected": selected_detectors["all_selected"],
        },
        "localization_map": str(localization_map) if localization_map is not None else None,
    }

    save_burst_timing_config(trigger_directory, timing_config)
    print(f"Saved burst timing config: {burst_timing_config_path(trigger_directory)}")


def run(
    trigger_directory,
    trigger_number,
    source_intervals=None,
    background_intervals=None,
    timescale=1.024,
    poly_order=1,
    channels_selection='standard',
    event_t0=0.0,
):

    """Run a non-interactive DoL localization from local TRIGDAT data.

    Args:
        trigger_directory (str or pathlib.Path): Directory containing the
            TRIGDAT file.
        trigger_number (str): Nine-digit GBM trigger identifier without the
            leading ``"bn"``.
        source_intervals (list[tuple], optional): Source intervals in seconds
            relative to trigger time.
        background_intervals (list[tuple], optional): Background intervals in
            seconds relative to trigger time.
        timescale (float, optional): TRIGDAT bin width in seconds.
            Default is 1.024.
        poly_order (int, optional): Polynomial background order. Default is 1.
        channels_selection (str, optional): Localization channel preset, either
            ``"standard"`` or ``"low"``. Default is ``standard``.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger. Default is 0.0.

    Returns:
        dict: Localization summary, selected detectors, map path, raw DoL
            output, and the effective timing and channel settings.

    Note:
        Missing intervals (default None) are restored from a compatible
        timing configuration or derived from TRIGDAT Bayesian Blocks.
        Saved settings can override the timescale and polynomial order.
        event_t0 sets the spacecraft geometry and does not shift the
        supplied trigger-relative intervals.
    """

    trigger_directory = Path(trigger_directory)

    trigdat = _load_trigdat(trigger_directory)

    saved_localization = _load_saved_localization_settings(
        trigger_directory,
        timescale,
        poly_order,
        channels_selection,
    )

    # Reuse persisted localization settings for reproducibility, while allowing
    # explicitly supplied source or background intervals to take precedence.
    if saved_localization is not None:
        if source_intervals is None:
            source_intervals = saved_localization["source_intervals"]

        if background_intervals is None:
            background_intervals = saved_localization["background_intervals"]

        timescale = saved_localization["timescale"]
        poly_order = saved_localization["poly_order"]
        channels_selection = saved_localization["channels_selection"]

        print(f"Loaded localization settings from timing YAML: {burst_timing_config_path(trigger_directory)}")

    # Derive TRIGDAT intervals only when either source or background timing is
    # unavailable, then fill only the settings not supplied by the caller.
    if source_intervals is None or background_intervals is None:
        derived_source_intervals, derived_background_intervals = (
            _derive_source_intervals_from_trigdat_bb(
                trigdat,
                timescale=timescale,
                channels_selection=channels_selection,
                source_interval=(
                    source_intervals[0]
                    if source_intervals is not None
                    and len(source_intervals) == 1
                    else None
                ),
            )
        )

        if source_intervals is None:
            source_intervals = derived_source_intervals

        if background_intervals is None:
            background_intervals = derived_background_intervals

    par_in = {
        'trigger_number': str(trigger_number),
        'source_intervals': source_intervals,
        'background_intervals': background_intervals,
        'timescale': timescale,
        'poly_order': poly_order,
    }

    mrates, brates = _compute_rates(par_in, trigdat)

    if np.any(~np.isfinite(brates)) or np.any(brates <= 0):
        print('Note: floored/cleaned some background rates to keep DoL stable.')

    sc_pos, sc_quat, trigframe, trigtime = _get_spacecraft_info(
        trigdat,
        event_t0=event_t0,
    )
    crange, energies = _select_energy_range(channels_selection)

    output = _run_dol_localization(
        par_in,
        crange,
        mrates,
        brates,
        sc_pos,
        sc_quat,
        energies,
        trigdat,
        trigger_directory,
        event_t0=event_t0,
    )

    localization_map = _save_localization_map(
        trigger_directory,
        trigdat,
        str(trigger_number),
        output,
        sc_pos,
        sc_quat,
        event_t0=event_t0,
    )

    summary = _summarize_output(output)
    selected_detectors = _select_detectors_from_localization(output)

    _save_localization_timing_config(
        trigger_directory,
        source_intervals,
        background_intervals,
        timescale,
        poly_order,
        channels_selection,
        selected_detectors,
        localization_map,
    )

    print('\nLocalization result:')
    print(f" RA:       {summary['ra']:.3f} deg")
    print(f" Dec:      {summary['dec']:.3f} deg")
    print(f" Err:      {summary['err']:.3f} deg")
    print(f" Zenith:   {summary['zen']:.3f} deg")
    print(f" NChi2:    {summary['nchi2']:.3f}")

    print('\nSelected detectors from localization:')
    print(f" NaI: {selected_detectors['nai_detectors']}")
    print(f" BGO: {selected_detectors['bgo_detector']}")

    return {
        'summary': summary,
        'selected_detectors': selected_detectors,
        'localization_map': localization_map,
        'output': output,
        'source_intervals': source_intervals,
        'background_intervals': background_intervals,
        'timescale': timescale,
        'poly_order': poly_order,
        'channels_selection': channels_selection,
    }
