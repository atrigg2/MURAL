"""Apply temporal selection tests for magnetar giant-flare candidates.

This module evaluates Bayesian-Block timing properties used to assess whether
a short transient is temporally consistent with the known extragalactic
magnetar giant-flare population. The tests include the width of the peak
Bayesian Block and the timing of the first statistically significant emission
relative to the peak.

The implementation follows the temporal-selection methodology described in
Trigg et al. (2024) and Trigg et al. (2026).

References:
    Trigg, A. C., et al. 2024, Astronomy & Astrophysics, 687, A173.
    Trigg, A. C., et al. 2026, Astronomy & Astrophysics, 710, A139.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from gdt.core.background.fitter import BackgroundRates


@dataclass
class MGFTempTestResult:

    """Temporal-test measurements and pass/fail diagnostics for one burst.

    Attributes:
        peak_bin_index (int): Index of the highest-rate Bayesian Block.
        peak_bin_width (float): Width of the peak Bayesian Block in seconds.
        max_width_threshold (float): Maximum allowed peak-block width in seconds.
        passes_width_test (bool): Whether the peak-block width criterion passes.
        t_centers (numpy.ndarray): Legacy signed half-width values,
            computed as (abs(right) - abs(left)) / 2 in seconds.
            These are not arithmetic block midpoints.
        bkgd_centers (numpy.ndarray): Background-bin indices matched to the
            Bayesian-Block center values.
        snr (numpy.ndarray): Legacy background-only Poisson significance proxy.
            Empty if the width test fails.
        first_significant_bin_index (int | None): Index of the first block
            exceeding the significance threshold.
        sig_snr_threshold (float): Minimum SNR used to define significant emission.
        nearest_sig_bin_threshold (float): Maximum allowed rise time in seconds.
        passes_sig_timing_test (bool): Whether the rise-time criterion passes.
        passes_all (bool): Whether all temporal criteria pass.
        edges (numpy.ndarray): Bayesian-Block edges in seconds relative to trigger.
        rates (numpy.ndarray): Native Bayesian Block rate in counts per second,
            normalized by summed detector exposure.
        counts (numpy.ndarray): Total counts in each Bayesian Block.
    """

    peak_bin_index: int
    peak_bin_width: float
    max_width_threshold: float
    passes_width_test: bool
    t_centers: np.ndarray
    bkgd_centers: np.ndarray
    snr: np.ndarray
    first_significant_bin_index: Optional[int]
    sig_snr_threshold: float
    nearest_sig_bin_threshold: float
    passes_sig_timing_test: bool
    passes_all: bool
    edges: np.ndarray
    rates: np.ndarray
    counts: np.ndarray


def _build_summed_background(session):

    """Combine all fitted detector-group background models for temporal testing.

    Args:
        session (dict): Shared analysis state containing the fitted background
            result under ``"bkgd_fit"``.

    Returns:
        (:class:`~gdt.core.background.primitives.BackgroundRates`): Integrated
            background rates on a common time grid.

    Raises:
        ValueError: If no fitted background or groups are available, or if
            group background time grids differ.

    Note:
        Group rates are summed and uncertainties combined in quadrature.
        This legacy test does not restrict backgrounds to timing detectors.
    """

    bkgd_result = session.get("bkgd_fit")
    if bkgd_result is None:
        raise ValueError("session['bkgd_fit'] is required for MGF temporal tests.")

    groups = list(bkgd_result.groups.values())
    if not groups:
        raise ValueError("No fitted detector background groups")
    backgrounds = [group.integrated_background for group in groups]
    reference = backgrounds[0]
    rate_arrays, variance_arrays = [], []
    for background in backgrounds:
        if not (np.allclose(background.tstart, reference.tstart) and
                np.allclose(background.tstop, reference.tstop)):
            raise ValueError("Detector-group background time grids differ")
        rate_arrays.append(np.asarray(background.rates, dtype=float).reshape(-1))
        variance_arrays.append(
            np.asarray(background.rate_uncertainty, dtype=float).reshape(-1) ** 2
        )
    rates = np.sum(rate_arrays, axis=0)
    uncertainties = np.sqrt(np.sum(variance_arrays, axis=0))
    return BackgroundRates(
        rates[:, None], uncertainties[:, None],
        reference.tstart, reference.tstop,
        np.array([0.0]), np.array([1.0]),
        exposure=reference.exposure,
    )


def run(
    session,
    max_width: float = 0.025,
    sig_snr: float = 3.5,
    nearest_sig_bin: float = 0.02,
) -> MGFTempTestResult:

    """Apply the temporal magnetar giant-flare candidate criteria.

    Args:
        session (dict): Shared analysis state containing Bayesian-Blocks and
            background-fit results.
        max_width (float, optional): Exclusive peak-block width threshold in
            seconds. Default is 0.025.
        sig_snr (float, optional): Minimum signal-to-noise ratio used to identify
            significant emission. Default is 3.5.
        nearest_sig_bin (float, optional): Exclusive signed rise-time threshold
            in seconds, measured from the first significant block left edge
            to the peak block midpoint.
            Default is 0.02.

    Returns:
        (:class:`MGFTempTestResult`): Temporal measurements and individual
            and combined pass/fail results.

    Raises:
        ValueError: If the Bayesian-Blocks result is missing.
        RuntimeError: If the Bayesian-Blocks arrays are inconsistent or a
            required background bin cannot be identified.

    Note:
        The peak-width and rise-time criteria implement the temporal-selection
        approach described by Trigg et al. (2024, 2026). The significance
        calculation retains the original signed half-width convention and
        uses the integrated backgrounds of all fitted groups. The rise-time
        test uses the signed time difference. These are temporal screening
        criteria, not a determination of physical origin.

    References:
        Trigg, A. C., et al. 2024, Astronomy & Astrophysics, 687, A173.
        Trigg, A. C., et al. 2026, Astronomy & Astrophysics, 710, A139.
    """

    bb_result = session["bb_result"]
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for MGF temporal tests.")

    edges = np.asarray(bb_result.edges, dtype=float)
    rates = np.asarray(bb_result.rates, dtype=float)
    counts = np.asarray(bb_result.counts, dtype=float)

    if len(edges) < 2:
        raise RuntimeError("At least two Bayesian Block edges are required.")
    if len(rates) != len(edges) - 1:
        raise RuntimeError("BB rates must have length len(edges) - 1.")
    if len(counts) != len(edges) - 1:
        raise RuntimeError("BB counts must have length len(edges) - 1.")

    # The first temporal criterion tests whether the brightest Bayesian Block
    # is sufficiently narrow to resemble the fast peaks seen in the MGF
    # candidates discussed by Trigg et al. (2024, 2026).
    bin_widths = edges[1:] - edges[:-1]
    peak_bin_index = int(np.argmax(rates))
    peak_bin_width = float(bin_widths[peak_bin_index])
    passes_width_test = peak_bin_width < max_width

    print(f"Peak BB bin index: {peak_bin_index}")
    print(f"Peak BB bin width: {peak_bin_width:.6f} s")
    print(f"Width threshold:   {max_width:.6f} s")

    if passes_width_test:
        print("Width test: PASS")
        print(
            f"The peak Bayesian Block width ({peak_bin_width:.6f} s) is below "
            f"the threshold ({max_width:.6f} s)."
        )
    else:
        print("Width test: FAIL")
        print(
            "This event is not consistent with the temporal characteristics "
            "of the known MGF population."
        )
        print(
            f"The peak Bayesian Block width ({peak_bin_width:.6f} s) exceeds "
            f"the threshold ({max_width:.6f} s)."
        )

    # Initialize significance-test outputs so a burst that fails the peak-width
    # criterion still returns a complete, consistently structured result.
    t_centers = np.array([], dtype=float)
    bkgd_centers = np.array([], dtype=int)
    snr = np.array([], dtype=float)
    first_significant_bin_index = None
    passes_sig_timing_test = False

    if passes_width_test:
        # Preserve the center convention used by the original temporal-test
        # implementation so the significance calculation remains consistent
        # with the published-analysis workflow.
        t_centers = (np.abs(edges[1:]) - np.abs(edges[:-1])) / 2.0

        lc_bkgd = _build_summed_background(session)
        bkgd_centers_list = []

        # Match each legacy signed half-width value to the lower background-bin
        # edge so the significance calculation samples the fitted background
        # on the same time grid used by the original temporal-test workflow.
        for t_center in t_centers:
            bkgd_center = lc_bkgd.closest_time_edge(t_center, which='low')
            bkgd_result = np.where(lc_bkgd.tstart == bkgd_center)
            if len(bkgd_result[0]) == 0:
                raise RuntimeError("Could not map BB bin center to a background bin.")
            bkgd_centers_list.append(int(bkgd_result[0][0]))

        bkgd_centers = np.asarray(bkgd_centers_list, dtype=int)

        bkgd_rates = np.asarray(lc_bkgd.rates, dtype=float).squeeze()
        if bkgd_rates.ndim != 1:
            raise RuntimeError("Expected a 1D summed background rate array after energy integration.")

        # Preserve the legacy effective-width term used by the published
        # temporal-test implementation when converting background rates
        # into expected counts for each Bayesian Block.
        legacy_width_term = 2.0 * np.abs(t_centers)
        model_counts = bkgd_rates[bkgd_centers] * legacy_width_term

        # Estimate the excess above the modeled background using the Poisson
        # variance expected from the background counts in each Bayesian Block.
        with np.errstate(divide='ignore', invalid='ignore'):
            snr = (counts - model_counts) / np.sqrt(model_counts)

        snr = np.where(np.isfinite(snr), snr, 0.0)

        # The second temporal criterion identifies the earliest Bayesian Block
        # with significant excess emission, following the rise-time selection
        # used in Trigg et al. (2024, 2026).
        sig_candidates = np.where(snr > sig_snr)[0]
        if len(sig_candidates) > 0:
            first_significant_bin_index = int(sig_candidates[0])

            sig_time = float(edges[first_significant_bin_index])
            peak_time = float(0.5 * (edges[peak_bin_index] + edges[peak_bin_index + 1]))

            print(f"First significant bin index:    {first_significant_bin_index}")
            print(f"First significant bin left edge:{sig_time:.6f}")
            print(f"Peak bin center:                {peak_time:.6f}")
            print(f"Rise time threshold:            {nearest_sig_bin:.6f} s")
            print(f"SNR threshold:                  {sig_snr:.3f}")

            # Measure the rise interval from the left edge of the first significant
            # block to the center of the peak block, matching the temporal criterion
            # used by Trigg et al. (2024, 2026).
            passes_sig_timing_test = ((peak_time - sig_time) < nearest_sig_bin)

            if passes_sig_timing_test:
                print("Rise-time test: PASS")
                print(
                    f"The rise time ({(peak_time - sig_time):.6f} s) is below "
                    f"the threshold ({nearest_sig_bin:.6f} s)."
                )
            else:
                print("Rise-time test: FAIL")
                print(
                    "This event is not consistent with the temporal characteristics "
                    "of the known MGF population."
                )
                print(
                    f"The rise time ({(peak_time - sig_time):.6f} s) exceeds "
                    f"the threshold ({nearest_sig_bin:.6f} s)."
                )
        else:
            print("Rise-time test: FAIL")
            print(
                "This event is not consistent with the temporal characteristics "
                "of the known MGF population."
            )
            print(f"No Bayesian Block exceeded the significance threshold (SNR > {sig_snr:.3f}).")

    passes_all = passes_width_test and passes_sig_timing_test
    
    if passes_all:
        print("Overall temporal test result: PASS")
        print(
            "This event is consistent with the temporal characteristics "
            "of the known MGF population."
        )
    else:
        print("Overall temporal test result: FAIL")
        print(
            "This event is not consistent with the temporal characteristics "
            "of the known MGF population."
        )

    return MGFTempTestResult(
        peak_bin_index=peak_bin_index,
        peak_bin_width=peak_bin_width,
        max_width_threshold=max_width,
        passes_width_test=passes_width_test,
        t_centers=t_centers,
        bkgd_centers=bkgd_centers,
        snr=snr,
        first_significant_bin_index=first_significant_bin_index,
        sig_snr_threshold=sig_snr,
        nearest_sig_bin_threshold=nearest_sig_bin,
        passes_sig_timing_test=passes_sig_timing_test,
        passes_all=passes_all,
        edges=edges,
        rates=rates,
        counts=counts,
    )