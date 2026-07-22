from dataclasses import dataclass
from typing import Optional

import numpy as np
from gdt.core.background.fitter import BackgroundRates


@dataclass
class MGFTempTestResult:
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
    """
    Reuse the already-selected background fits from bkgd_fit.py and combine the
    NaI/BGO integrated backgrounds into a single plot/test background object.
    """
    bkgd_result = session.get("bkgd_fit")
    if bkgd_result is None:
        raise ValueError("session['bkgd_fit'] is required for MGF temporal tests.")

    nai_lc_bkgd = bkgd_result.nai.integrated_background

    if bkgd_result.bgo is None:
        rates = np.asarray(nai_lc_bkgd.rates, dtype=float)
        rate_unc = np.asarray(nai_lc_bkgd.rate_uncertainty, dtype=float)

        return BackgroundRates(
            rates[:, None],
            rate_unc[:, None],
            nai_lc_bkgd.tstart,
            nai_lc_bkgd.tstop,
            np.array([0.0]),
            np.array([1.0]),
            exposure=nai_lc_bkgd.exposure,
        )

    bgo_lc_bkgd = bkgd_result.bgo.integrated_background

    if len(nai_lc_bkgd.tstart) != len(bgo_lc_bkgd.tstart):
        raise ValueError("NaI and BGO background light curves have different numbers of bins.")

    if not (
        np.allclose(nai_lc_bkgd.tstart, bgo_lc_bkgd.tstart) and
        np.allclose(nai_lc_bkgd.tstop, bgo_lc_bkgd.tstop)
    ):
        raise ValueError("NaI and BGO background light curves are not time-aligned.")

    rates = np.asarray(nai_lc_bkgd.rates, dtype=float) + np.asarray(bgo_lc_bkgd.rates, dtype=float)
    rate_unc = np.sqrt(
        np.asarray(nai_lc_bkgd.rate_uncertainty, dtype=float) ** 2 +
        np.asarray(bgo_lc_bkgd.rate_uncertainty, dtype=float) ** 2
    )

    return BackgroundRates(
        rates[:, None],
        rate_unc[:, None],
        nai_lc_bkgd.tstart,
        nai_lc_bkgd.tstop,
        np.array([0.0]),
        np.array([1.0]),
        exposure=nai_lc_bkgd.exposure,
    )


def run(
    session,
    max_width: float = 0.025,
    sig_snr: float = 3.5,
    nearest_sig_bin: float = 0.02,
) -> MGFTempTestResult:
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

    # Initialize outputs even if width test fails
    t_centers = np.array([], dtype=float)
    bkgd_centers = np.array([], dtype=int)
    snr = np.array([], dtype=float)
    first_significant_bin_index = None
    passes_sig_timing_test = False

    if passes_width_test:
        # Preserve the legacy center definition from your reference script
        t_centers = (np.abs(edges[1:]) - np.abs(edges[:-1])) / 2.0

        lc_bkgd = _build_summed_background(session)
        bkgd_centers_list = []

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

        legacy_width_term = 2.0 * np.abs(t_centers)
        model_counts = bkgd_rates[bkgd_centers] * legacy_width_term

        with np.errstate(divide='ignore', invalid='ignore'):
            snr = (counts - model_counts) / np.sqrt(model_counts)

        snr = np.where(np.isfinite(snr), snr, 0.0)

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