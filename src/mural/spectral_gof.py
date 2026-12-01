"""Goodness-of-fit tests for MURAL spectral fits.

Two goodness-of-fit methods are supported:

``kaastra``
    Analytic goodness-of-fit calculation based on the expected value and
    variance of the Cash statistic following Kaastra (2017). This is the
    default for P-stat. Channel moments are evaluated by direct Poisson sums
    and rescaled to GDT's P-stat convention (C = 2 P).

``monte_carlo``
    Parametric-bootstrap goodness-of-fit calculation.  Spectra are simulated
    from the fitted model, each realization is refit with Nelder-Mead, and the
    observed statistic is compared with the resulting empirical distribution.
    This is the default for PG-stat and may also be requested for P-stat.
    P-values are withheld if any simulation/refit fails.

Both methods require the active preprocessing and fitted-background session
in addition to the completed spectral fit. A native GDT fitter archive alone
is not a complete input for these diagnostics. GOF is independent of optimizer
convergence and does not select or certify the optimizer solution.

The Monte Carlo implementation deliberately simulates source and background
components separately rather than using ``PhaSimulator.simulate_sum()``.  The
installed GDT implementation applies an incorrect stochastic-rounding step to
integer Poisson background realizations when combining source and background.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import warnings

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from scipy.stats import norm, poisson

from gdt.core.background.primitives import BackgroundSpectrum
from gdt.core.data_primitives import EnergyBins, Gti
from gdt.core.pha import Pha
from gdt.core.simulate.pha import PhaSimulator

from . import spectral_fitting
from .missions import get_adapter


# ---------------------------------------------------------------------------
# Worker state
#
# The multiprocessing implementation uses fork on Linux.  The large GDT
# response and background objects are constructed once in the parent process
# and inherited by worker processes.
# ---------------------------------------------------------------------------

_WORKER_DETECTORS = None
_WORKER_RSP_LIST = None
_WORKER_BKGDS = None
_WORKER_BACK_SPECS = None
_WORKER_EXPOSURES = None
_WORKER_CHANNEL_MASKS = None
_WORKER_OBSERVED_PARAMETERS = None
_WORKER_SRC_RANGE = None
_WORKER_MODEL_NAME = None
_WORKER_STATISTIC_NAME = None
MONTE_CARLO_OPTIMIZER = "Nelder-Mead"
THREE_SIGMA_TWO_SIDED_P = float(2.0 * norm.sf(3.0))


@dataclass
class SpectralGOFResult:
    """Store spectral goodness-of-fit diagnostics.

    Attributes:
        method (str): Goodness-of-fit method.
        model_name (str): Spectral model name.
        observed_statistic (float): Observed fit statistic.
        p_value (float): Upper-tail probability, or None if unavailable.
        degrees_of_freedom (int, optional): Fitted degrees of freedom.
        n_channels (int, optional): Number of fitted detector channels.
        expected_statistic (float, optional): Expected P-stat (Kaastra).
        statistic_variance (float, optional): P-stat variance (Kaastra).
        statistic_sigma (float, optional): P-stat standard deviation (Kaastra).
        z (float, optional): Standardized statistic deviation (Kaastra).
        two_sided_p_value (float, optional): Two-sided tail probability.
        within_3sigma (bool, optional): Whether the statistic is within three
            standard deviations (Kaastra), or passes the corresponding
            two-sided probability threshold (Monte Carlo).
        simulated_statistics (np.ndarray, optional): Successful simulated
            fit statistics.
        n_simulations (int, optional): Number of requested realizations.
        n_exceeding (int, optional): Number exceeding or equaling the observed
            statistic.
        successful_fits (int, optional): Number of successful refits.
        failed_fits (int, optional): Number of failed refits.
        failures (list of dict, optional): Simulation failure diagnostics.
        optimizer (str, optional): Simulation refit optimizer.
        runtime_seconds (float): Diagnostic runtime in seconds.
        workers (int, optional): Monte Carlo worker count.
        seed (int, optional): Monte Carlo random seed.

    Note:
        Inapplicable or unavailable diagnostic fields are None. A passing
        goodness-of-fit diagnostic is not sufficient to establish model
        adequacy or optimizer convergence.
    """

    method: str
    model_name: str

    observed_statistic: float
    p_value: float | None

    degrees_of_freedom: int | None = None
    n_channels: int | None = None

    # Kaastra products.
    expected_statistic: float | None = None
    statistic_variance: float | None = None
    statistic_sigma: float | None = None
    z: float | None = None
    two_sided_p_value: float | None = None
    within_3sigma: bool | None = None

    # Monte Carlo products.
    simulated_statistics: np.ndarray | None = None
    n_simulations: int | None = None
    n_exceeding: int | None = None
    successful_fits: int | None = None
    failed_fits: int | None = None
    failures: list[dict[str, Any]] | None = None

    optimizer: str | None = None
    runtime_seconds: float = 0.0
    workers: int | None = None
    seed: int | None = None

    @property
    def mean_simulated_statistic(self) -> float:
        """Return the mean Monte Carlo fit statistic."""

        if (
            self.simulated_statistics is None
            or self.simulated_statistics.size == 0
        ):
            return float("nan")

        return float(
            np.mean(
                self.simulated_statistics
            )
        )

    @property
    def median_simulated_statistic(self) -> float:
        """Return the median Monte Carlo fit statistic."""

        if (
            self.simulated_statistics is None
            or self.simulated_statistics.size == 0
        ):
            return float("nan")

        return float(
            np.median(
                self.simulated_statistics
            )
        )

    @property
    def std_simulated_statistic(self) -> float:
        """Return the sample standard deviation of Monte Carlo statistics."""

        if (
            self.simulated_statistics is None
            or self.simulated_statistics.size < 2
        ):
            return float("nan")

        return float(
            np.std(
                self.simulated_statistics,
                ddof=1,
            )
        )


# ---------------------------------------------------------------------------
# Common fit-product preparation
# ---------------------------------------------------------------------------

def _prepare_fit_products(
    session,
    burst_dir,
    fit_result,
):
    """Reconstruct GDT detector products for a completed fit's diagnostics.

    Uses the current session's detector order, time interval, selected energy
    channels and fitted detector backgrounds. Rebuilds the PHA/response
    products via the mission adapter; it does not refit the background or the
    observed spectrum. The returned mapping contains PHA and response lists,
    background rates and integrated spectra, exposures, channel masks, and
    trigger-relative source interval. The session must match the original fit.
    """

    burst_dir = Path(
        burst_dir
    )

    cfg = session[
        "prep"
    ].config

    bb_result = session[
        "bb_result"
    ]

    src_range = tuple(
        fit_result.src_range
    )

    (
        detectors,
        tte_files,
        rsp_files,
    ) = spectral_fitting._load_detector_collections(
        burst_dir,
        use_bgo=cfg.use_bgo,
        detector_specs=session["prep"].detector_specs,
    )

    if list(
        fit_result.detectors
    ) != list(
        detectors
    ):
        raise RuntimeError(
            "Detector ordering differs between the completed spectral fit "
            "and the reconstructed detector collection."
        )

    specs = [spec for spec in session["prep"].detector_specs
             if spec.name in detectors]
    if [spec.name for spec in specs] != list(detectors):
        raise ValueError("GOF detector order differs from spectral fit")
    pha_list, rsp_list = get_adapter(specs[0]).build_spectral_fit_products(
        specs, tte_files, rsp_files,
        src_range=src_range,
        background_range=(cfg.bkg_t0, cfg.bkg_t1),
        event_t0=session["prep"].event_t0,
        bin_rate=bb_result.dt,
    )

    bkgds = [
        session[
            "bkgd_fit"
        ].detector_backgrounds[
            detector.lower()
        ]
        for detector in detectors
    ]

    back_specs = [
        bkgd.integrate_time(
            src_range[0],
            src_range[1],
        )
        for bkgd in bkgds
    ]

    exposures = [
        pha.exposure
        for pha in pha_list
    ]

    channel_masks = [
        np.asarray(
            pha.channel_mask,
            dtype=bool,
        )
        for pha in pha_list
    ]

    return {
        "detectors": detectors,
        "pha_list": pha_list,
        "rsp_list": rsp_list,
        "bkgds": bkgds,
        "back_specs": back_specs,
        "exposures": exposures,
        "channel_masks": channel_masks,
        "src_range": src_range,
    }


# ---------------------------------------------------------------------------
# Kaastra goodness of fit
# ---------------------------------------------------------------------------

def _kaastra_bin_moments(
    mu,
    tail_probability=1.0e-12,
):
    """Return expected C-stat and variance for one Poisson channel.

    The Poisson sums are evaluated directly rather than using piecewise
    numerical approximations to the Kaastra moments.
    """

    mu = float(
        mu
    )

    if mu < 0.0:
        raise ValueError(
            f"Expected counts must be non-negative; got {mu}."
        )

    if mu == 0.0:
        return 0.0, 0.0

    lower = poisson.ppf(
        tail_probability / 2.0,
        mu,
    )

    upper = poisson.ppf(
        1.0 - tail_probability / 2.0,
        mu,
    )

    k_min = max(
        0,
        int(lower),
    )

    k_max = int(
        upper
    )

    k = np.arange(
        k_min,
        k_max + 1,
        dtype=float,
    )

    probabilities = poisson.pmf(
        k,
        mu,
    )

    term = (
        mu
        - k
    )

    nonzero = (
        k > 0.0
    )

    term[nonzero] += (
        k[nonzero]
        * np.log(
            k[nonzero]
            / mu
        )
    )

    # Conventional modified Cash statistic:
    #
    # C = 2 * [mu - k + k ln(k / mu)]
    c_expected = (
        2.0
        * np.sum(
            probabilities
            * term
        )
    )

    second_moment = (
        4.0
        * np.sum(
            probabilities
            * term**2
        )
    )

    c_variance = (
        second_moment
        - c_expected**2
    )

    # Protect against tiny negative values caused by floating-point
    # roundoff.
    c_variance = max(
        float(
            c_variance
        ),
        0.0,
    )

    return (
        float(
            c_expected
        ),
        c_variance,
    )


def _run_kaastra(
    fit_result,
    model_name,
    products,
):
    """Evaluate conditional Kaastra moments for one completed P-stat fit.

    GDT supplies response-folded source counts. Add fitted background rates
    integrated over the PHA time interval and scaled by PHA exposure, using
    only the fitted channel mask. Sum the Poisson channel moments and scale
    from Cash to P-stat units. Normal-tail probabilities use the resulting
    standardized difference between observed and expected P-stat. This
    calculation holds the fitted model and background predictions fixed.
    """

    start_time = perf_counter()

    model_spectra = (
        fit_result.fitter.model_count_spectrum()
    )

    detectors = products[
        "detectors"
    ]

    pha_list = products[
        "pha_list"
    ]

    bkgds = products[
        "bkgds"
    ]

    if (
        len(
            model_spectra
        )
        != len(
            detectors
        )
    ):
        raise RuntimeError(
            "Number of response-folded model spectra does not match "
            "the number of fitted detectors."
        )

    total_ce = 0.0
    total_cv = 0.0
    total_channels = 0

    for (
        detector,
        pha,
        model_spectrum,
        bkgd,
    ) in zip(
        detectors,
        pha_list,
        model_spectra,
        bkgds,
    ):
        channel_mask = np.asarray(
            pha.channel_mask,
            dtype=bool,
        )

        # GDT model_count_spectrum() supplies response-folded source counts
        # in the channels included in the spectral fit.
        source_counts = np.asarray(
            model_spectrum.counts,
            dtype=float,
        )

        back_spec = bkgd.integrate_time(
            *pha.time_range
        )

        background_rates = np.asarray(
            back_spec.rates,
            dtype=float,
        )[
            channel_mask
        ]

        if (
            source_counts.size
            != background_rates.size
        ):
            raise RuntimeError(
                f"{detector}: source/background channel mismatch: "
                f"{source_counts.size} vs {background_rates.size}"
            )

        background_counts = (
            background_rates
            * float(
                pha.exposure
            )
        )

        expected_counts = (
            source_counts
            + background_counts
        )

        if np.any(
            expected_counts < 0.0
        ):
            raise RuntimeError(
                f"{detector}: negative expected counts encountered."
            )

        for mu in expected_counts:
            ce_i, cv_i = (
                _kaastra_bin_moments(
                    mu
                )
            )

            total_ce += ce_i
            total_cv += cv_i

        total_channels += (
            expected_counts.size
        )

    observed_statistic = float(
        fit_result.fitter.statistic
    )

    # MURAL P-stat uses the same Poisson deviance as the conventional
    # modified Cash statistic but without the factor of two:
    #
    #     C = 2 * P
    #
    # Therefore:
    #
    #     E[P]   = E[C] / 2
    #     Var(P) = Var(C) / 4
    expected_statistic = (
        total_ce
        / 2.0
    )

    statistic_variance = (
        total_cv
        / 4.0
    )

    statistic_sigma = float(
        np.sqrt(
            statistic_variance
        )
    )

    if statistic_sigma > 0.0:
        z = float(
            (
                observed_statistic
                - expected_statistic
            )
            / statistic_sigma
        )

        p_value = float(
            norm.sf(
                z
            )
        )

        two_sided_p_value = float(
            2.0
            * norm.sf(
                abs(
                    z
                )
            )
        )

        within_3sigma = bool(
            abs(
                z
            )
            <= 3.0
        )

    else:
        z = float(
            "nan"
        )

        p_value = None
        two_sided_p_value = None
        within_3sigma = None

    runtime_seconds = (
        perf_counter()
        - start_time
    )

    return SpectralGOFResult(
        method="kaastra",
        model_name=model_name,
        observed_statistic=observed_statistic,
        p_value=p_value,
        degrees_of_freedom=int(
            fit_result.fitter.dof
        ),
        n_channels=total_channels,
        expected_statistic=float(
            expected_statistic
        ),
        statistic_variance=float(
            statistic_variance
        ),
        statistic_sigma=statistic_sigma,
        z=z,
        two_sided_p_value=two_sided_p_value,
        within_3sigma=within_3sigma,
        runtime_seconds=runtime_seconds,
    )


# ---------------------------------------------------------------------------
# Monte Carlo helpers
# ---------------------------------------------------------------------------

def _model_with_starting_parameters(
    model_name,
    free_parameters,
):
    """Create a fresh GDT model initialized at supplied free parameters."""

    model, _ = spectral_fitting._get_model(
        model_name
    )

    defaults = np.asarray(
        model.default_values,
        dtype=float,
    )

    free = np.asarray(
        model.free,
        dtype=bool,
    )

    defaults[free] = np.asarray(
        free_parameters,
        dtype=float,
    )

    model.default_values = (
        defaults.tolist()
    )

    return model


def _profile_pgstat_backgrounds(
    fit_result,
    products,
):
    """Return plug-in background spectra for PG-stat simulations.

    PG-stat profiles the unknown true background rate in each fitted
    channel.  Use the same analytic profile solution as GDT's pgstat
    likelihood, evaluated at the observed best-fit source model.

    Channels excluded from the spectral fit retain the nominal
    background rate because they do not affect the fit.
    """

    model_spectra = (
        fit_result.fitter.model_count_spectrum()
    )

    profiled_backgrounds = []

    for (
        pha,
        model_spectrum,
        back_spec,
        channel_mask,
    ) in zip(
        products["pha_list"],
        model_spectra,
        products["back_specs"],
        products["channel_masks"],
    ):
        exposure = float(
            pha.exposure
        )

        # spectral_fitting.py does not provide a separate background
        # exposure to SpectralFitterPgstat, so GDT uses the source
        # exposure as back_exp.
        back_exp = exposure

        obs_counts = np.asarray(
            pha.data.counts,
            dtype=float,
        )[channel_mask]

        source_rates = (
            np.asarray(
                model_spectrum.counts,
                dtype=float,
            )
            / exposure
        )

        back_rates = np.asarray(
            back_spec.rates,
            dtype=float,
        )[channel_mask]

        back_rate_uncertainty = np.asarray(
            back_spec.rate_uncertainty,
            dtype=float,
        )[channel_mask]

        if np.any(
            back_rate_uncertainty <= 0.0
        ):
            raise RuntimeError(
                "PG-stat Monte Carlo requires positive "
                "background uncertainties in every fitted channel."
            )

        back_counts = (
            back_rates
            * back_exp
        )

        back_var = (
            back_rate_uncertainty**2
            * back_exp**2
        )

        profiled_rates = np.empty_like(
            back_rates
        )

        positive = (
            obs_counts > 0.0
        )

        # Same profile solution used internally by GDT pgstat.
        if np.any(
            positive
        ):
            n = obs_counts[
                positive
            ]

            s = source_rates[
                positive
            ]

            b = back_counts[
                positive
            ]

            v = back_var[
                positive
            ]

            q = (
                exposure
                * v
                - back_exp
                * b
                + back_exp**2
                * s
            )

            r = (
                exposure
                * v
                * s
                - n
                * v
                - back_exp
                * b
                * s
            )

            discriminant = np.sqrt(
                q**2
                - 4.0
                * back_exp**2
                * r
            )

            discriminant[
                q < 0.0
            ] *= -1.0

            with np.errstate(
                divide="ignore",
                invalid="ignore",
            ):
                f = (
                    -q
                    + discriminant
                ) / (
                    2.0
                    * back_exp**2
                )

                f_alt = (
                    2.0
                    * r
                ) / (
                    -q
                    + discriminant
                )

            use_alt = (
                f < 0.0
            )

            f[
                use_alt
            ] = f_alt[
                use_alt
            ]

            bad = (
                ~np.isfinite(
                    f
                )
            )

            if np.any(
                bad
            ):
                f[
                    bad
                ] = back_rates[
                    positive
                ][
                    bad
                ]

            profiled_rates[
                positive
            ] = f

        # For zero-count channels, differentiate the zero-count
        # PG-stat expression with respect to the nuisance background.
        if np.any(
            ~positive
        ):
            profiled_rates[
                ~positive
            ] = (
                back_counts[
                    ~positive
                ]
                / back_exp
                - exposure
                * back_var[
                    ~positive
                ]
                / back_exp**2
            )

        # The generative Poisson background intensity must be physical.
        profiled_rates = np.maximum(
            profiled_rates,
            0.0,
        )

        full_rates = np.asarray(
            back_spec.rates,
            dtype=float,
        ).copy()

        full_rates[
            channel_mask
        ] = profiled_rates

        profiled_backgrounds.append(
            BackgroundSpectrum(
                full_rates,
                np.asarray(
                    back_spec.rate_uncertainty,
                    dtype=float,
                ).copy(),
                np.asarray(
                    back_spec.lo_edges,
                    dtype=float,
                ).copy(),
                np.asarray(
                    back_spec.hi_edges,
                    dtype=float,
                ).copy(),
                back_spec.exposure,
            )
        )

    return profiled_backgrounds


def _fit_one_simulation(
    job,
):
    """Simulate and refit one joint GBM realization."""

    simulation_number, seed = job

    detector_seed_sequences = (
        np.random.SeedSequence(
            seed
        ).spawn(
            len(
                _WORKER_DETECTORS
            )
        )
    )

    detector_rngs = [
        np.random.default_rng(
            seed_sequence
        )
        for seed_sequence
        in detector_seed_sequences
    ]

    # PG-stat requires an additional independent Gaussian realization
    # of the measured background spectrum.
    if (
        _WORKER_STATISTIC_NAME
        == "pgstat"
    ):
        gaussian_rngs = [
            np.random.default_rng(
                seed_sequence.spawn(
                    1
                )[0]
            )
            for seed_sequence
            in detector_seed_sequences
        ]
    else:
        gaussian_rngs = [
            None
            for _ in detector_seed_sequences
        ]

    simulation_model, _ = (
        spectral_fitting._get_model(
            _WORKER_MODEL_NAME
        )
    )

    sim_phas = []
    sim_bkgds = []

    # ------------------------------------------------------------------
    # Corrected GDT simulation path.
    #
    # Source and background are generated separately.  We do not call
    # PhaSimulator.simulate_sum() or to_pha(), because the installed GDT
    # implementation incorrectly adds one count to integer Poisson
    # background realizations during its stochastic-rounding step.
    # ------------------------------------------------------------------

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="overflow encountered in exp",
            category=RuntimeWarning,
        )

        for (
            rsp,
            back_spec,
            exposure,
            channel_mask,
            rng,
            gaussian_rng,
        ) in zip(
            _WORKER_RSP_LIST,
            _WORKER_BACK_SPECS,
            _WORKER_EXPOSURES,
            _WORKER_CHANNEL_MASKS,
            detector_rngs,
            gaussian_rngs,
        ):
            simulator = PhaSimulator(
                rsp,
                simulation_model,
                _WORKER_OBSERVED_PARAMETERS,
                exposure,
                back_spec,
                "Poisson",
                rng=rng,
            )

            simulated_background = (
                simulator.simulate_background(
                    1
                )[0]
            )

            simulated_source = (
                simulator.simulate_source(
                    1
                )[0]
            )

            counts = (
                np.asarray(
                    simulated_background.counts,
                    dtype=np.int64,
                )
                + np.asarray(
                    simulated_source.counts,
                    dtype=np.int64,
                )
            )

            simulated_data = EnergyBins(
                counts,
                simulated_source.lo_edges,
                simulated_source.hi_edges,
                simulated_source.exposure,
            )

            sim_pha = Pha.from_data(
                simulated_data,
                gti=Gti.from_list(
                    [
                        (
                            _WORKER_SRC_RANGE[0],
                            _WORKER_SRC_RANGE[1],
                        )
                    ]
                ),
                channel_mask=channel_mask,
            )

            sim_phas.append(
                sim_pha
            )

            if (
                _WORKER_STATISTIC_NAME
                == "pgstat"
            ):
                gaussian_simulator = PhaSimulator(
                    rsp,
                    simulation_model,
                    _WORKER_OBSERVED_PARAMETERS,
                    exposure,
                    back_spec,
                    "Gaussian",
                    rng=gaussian_rng,
                )

                simulated_background_model = (
                    gaussian_simulator.simulate_background(
                        1
                    )[0]
                )

                sim_bkgds.append(
                    simulated_background_model
                )

    # ------------------------------------------------------------------
    # Nelder-Mead refit.
    # ------------------------------------------------------------------

    refit_model = (
        _model_with_starting_parameters(
            _WORKER_MODEL_NAME,
            _WORKER_OBSERVED_PARAMETERS,
        )
    )

    fitter_class, _ = (
        spectral_fitting._get_fitter_class(
            _WORKER_STATISTIC_NAME
        )
    )

    method_name, fit_options = (
        spectral_fitting._get_fit_method(
            MONTE_CARLO_OPTIMIZER
        )
    )

    if (
        _WORKER_STATISTIC_NAME
        == "pgstat"
    ):
        fit_bkgds = sim_bkgds
    else:
        fit_bkgds = _WORKER_BKGDS

    fitter = fitter_class(
        sim_phas,
        fit_bkgds,
        _WORKER_RSP_LIST,
        channel_masks=_WORKER_CHANNEL_MASKS,
        method=method_name,
    )

    # Evaluate the statistic at the starting parameters.  A legitimate
    # optimized result should not finish at a meaningfully worse point.
    starting_statistic = float(
        -fitter._fold_model(
            refit_model.fit_eval,
            _WORKER_OBSERVED_PARAMETERS,
        )
    )

    start_time = perf_counter()

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="overflow encountered in exp",
                category=RuntimeWarning,
            )

            fitter.fit(
                refit_model,
                options=fit_options,
            )

        fit_time = (
            perf_counter()
            - start_time
        )

        statistic = float(
            fitter.statistic
        )

        parameters = np.asarray(
            fitter.parameters,
            dtype=float,
        ).copy()

        finite = (
            np.isfinite(
                statistic
            )
            and np.all(
                np.isfinite(
                    parameters
                )
            )
        )

        no_worse_than_start = (
            finite
            and statistic
            <= (
                starting_statistic
                + 1.0e-6
            )
        )

        success = (
            bool(
                fitter.success
            )
            and finite
            and no_worse_than_start
        )

        return {
            "simulation": simulation_number,
            "success": success,
            "statistic": statistic,
            "starting_statistic": starting_statistic,
            "parameters": parameters,
            "fit_time": fit_time,
            "message": str(
                fitter.message
            ),
        }

    except Exception as exc:
        fit_time = (
            perf_counter()
            - start_time
        )

        return {
            "simulation": simulation_number,
            "success": False,
            "statistic": float(
                "nan"
            ),
            "starting_statistic": starting_statistic,
            "parameters": np.array(
                [],
                dtype=float,
            ),
            "fit_time": fit_time,
            "message": (
                f"{type(exc).__name__}: "
                f"{exc}"
            ),
        }


def _run_monte_carlo(
    fit_result,
    model_name,
    products,
    *,
    n_sims,
    workers,
    seed,
    progress,
):
    """Run a parametric-bootstrap GOF diagnostic with GDT spectral refits.

    Use the original detector products and fitted model parameters to simulate
    realizations, then refit each using Nelder-Mead. PG-stat additionally uses
    profiled background spectra and Gaussian background realizations. Compute
    finite-sample tail probabilities with a plus-one correction only if all
    requested refits succeed. Record failed fits instead of discarding them
    and reporting a p-value from a truncated sample.
    """

    global _WORKER_DETECTORS
    global _WORKER_RSP_LIST
    global _WORKER_BKGDS
    global _WORKER_BACK_SPECS
    global _WORKER_EXPOSURES
    global _WORKER_CHANNEL_MASKS
    global _WORKER_OBSERVED_PARAMETERS
    global _WORKER_SRC_RANGE
    global _WORKER_MODEL_NAME
    global _WORKER_STATISTIC_NAME

    if n_sims <= 0:
        raise ValueError(
            "n_sims must be greater than zero."
        )

    if workers <= 0:
        raise ValueError(
            "workers must be greater than zero."
        )

    observed_statistic = float(
        fit_result.fitter.statistic
    )

    observed_parameters = np.asarray(
        fit_result.fitter.parameters,
        dtype=float,
    ).copy()

    statistic_name = str(
        fit_result.statistic_name
    ).lower()

    if statistic_name not in {
        "pstat",
        "pgstat",
    }:
        raise ValueError(
            "Monte Carlo GOF currently supports "
            "P-stat and PG-stat fits only."
        )

    _WORKER_DETECTORS = products[
        "detectors"
    ]

    _WORKER_RSP_LIST = products[
        "rsp_list"
    ]

    _WORKER_BKGDS = products[
        "bkgds"
    ]

    if statistic_name == "pgstat":
        _WORKER_BACK_SPECS = (
            _profile_pgstat_backgrounds(
                fit_result,
                products,
            )
        )
    else:
        _WORKER_BACK_SPECS = products[
            "back_specs"
        ]

    _WORKER_EXPOSURES = products[
        "exposures"
    ]

    _WORKER_CHANNEL_MASKS = products[
        "channel_masks"
    ]

    _WORKER_OBSERVED_PARAMETERS = (
        observed_parameters
    )

    _WORKER_SRC_RANGE = products[
        "src_range"
    ]

    _WORKER_MODEL_NAME = (
        model_name
    )

    _WORKER_STATISTIC_NAME = (
        statistic_name
    )

    available_cpus = (
        os.cpu_count()
        or 1
    )

    workers = min(
        workers,
        available_cpus,
        n_sims,
    )

    if (
        "fork"
        not in mp.get_all_start_methods()
    ):
        raise RuntimeError(
            "The current Monte Carlo implementation requires the "
            "'fork' multiprocessing start method."
        )

    seed_sequences = (
        np.random.SeedSequence(
            seed
        ).spawn(
            n_sims
        )
    )

    jobs = [
        (
            simulation_number,
            int(
                seed_sequence.generate_state(
                    1,
                    dtype=np.uint64,
                )[0]
            ),
        )
        for (
            simulation_number,
            seed_sequence,
        ) in enumerate(
            seed_sequences,
            start=1,
        )
    ]

    results = []

    progress_step = max(
        1,
        n_sims // 10,
    )

    ctx = mp.get_context(
        "fork"
    )

    start_time = perf_counter()

    with ctx.Pool(
        processes=workers,
    ) as pool:
        for (
            completed,
            result,
        ) in enumerate(
            pool.imap_unordered(
                _fit_one_simulation,
                jobs,
                chunksize=1,
            ),
            start=1,
        ):
            results.append(
                result
            )

            if (
                progress
                and (
                    completed
                    % progress_step
                    == 0
                    or completed
                    == n_sims
                )
            ):
                failed_so_far = sum(
                    not item[
                        "success"
                    ]
                    for item in results
                )

                print(
                    f"{completed:4d}/{n_sims}: "
                    f"failed="
                    f"{failed_so_far}"
                )

    runtime_seconds = (
        perf_counter()
        - start_time
    )

    results.sort(
        key=lambda item:
        item[
            "simulation"
        ]
    )

    successful = [
        result
        for result in results
        if result[
            "success"
        ]
    ]

    failures = [
        result
        for result in results
        if not result[
            "success"
        ]
    ]

    simulated_statistics = np.asarray(
        [
            result[
                "statistic"
            ]
            for result in successful
        ],
        dtype=float,
    )

    n_exceeding = int(
        np.sum(
            simulated_statistics
            >= observed_statistic
        )
    )

    n_below = int(
        np.sum(
            simulated_statistics
            <= observed_statistic
        )
    )

    # Do not calculate p-values from a truncated Monte Carlo sample.
    if failures:
        p_value = None
        two_sided_p_value = None
        within_3sigma = None

    else:
        p_value = float(
            (
                1
                + n_exceeding
            )
            / (
                n_sims
                + 1
            )
        )

        lower_tail_p = float(
            (
                1
                + n_below
            )
            / (
                n_sims
                + 1
            )
        )

        two_sided_p_value = float(
            min(
                1.0,
                2.0
                * min(
                    p_value,
                    lower_tail_p,
                ),
            )
        )

        within_3sigma = bool(
            two_sided_p_value
            >= THREE_SIGMA_TWO_SIDED_P
        )

    n_channels = int(
        sum(
            np.count_nonzero(
                mask
            )
            for mask in products[
                "channel_masks"
            ]
        )
    )

    return SpectralGOFResult(
        method="monte_carlo",
        model_name=model_name,
        observed_statistic=observed_statistic,
        p_value=p_value,
        two_sided_p_value=two_sided_p_value,
        within_3sigma=within_3sigma,
        degrees_of_freedom=int(
            fit_result.fitter.dof
        ),
        n_channels=n_channels,
        simulated_statistics=simulated_statistics,
        n_simulations=n_sims,
        n_exceeding=n_exceeding,
        successful_fits=len(
            successful
        ),
        failed_fits=len(
            failures
        ),
        failures=failures,
        optimizer=MONTE_CARLO_OPTIMIZER,
        runtime_seconds=runtime_seconds,
        workers=workers,
        seed=seed,
    )


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def run(
    session,
    burst_dir,
    fit_result,
    model_name,
    *,
    method="auto",
    n_sims=1000,
    workers=4,
    seed=12345,
    progress=True,
):
    """Evaluate the goodness of fit of one completed spectral fit.

    Args:
        session (dict): Analysis state containing ``prep``, ``bb_result``,
            and ``bkgd_fit`` corresponding to the original fit.
        burst_dir (str or :class:`~pathlib.Path`): Original burst data directory.
        fit_result (:class:`~mural.spectral_fitting.SpectralFitResult`):
            Individual completed P-stat or PG-stat fit.
        model_name (str): Model name matching the supplied fit result.
        method (str, optional): ``"auto"`` (default), ``"kaastra"``, or
            ``"monte_carlo"``. Auto uses Kaastra for P-stat and Monte Carlo
            for PG-stat.
        n_sims (int, optional): Number of Monte Carlo realizations. Default
            is 1000.
        workers (int, optional): Number of Monte Carlo workers. Default is 4.
        seed (int, optional): Base simulation random seed. Default is 12345.
        progress (bool, optional): If True, report simulation progress.
            Default is True.

    Returns:
        (:class:`~mural.spectral_gof.SpectralGOFResult`): Goodness-of-fit
            statistics and diagnostics.

    Raises:
        ValueError: If the fit is incomplete, the model does not match, or
            the statistic or diagnostic method is unsupported.

    Note:
        The original detector and background products are required; a saved
        fitter alone is insufficient. Monte Carlo p-values are None if any
        simulation or refit fails. This diagnostic does not change the
        selected spectral model or optimizer.
    """

    if fit_result is None:
        raise ValueError(
            "fit_result is required."
        )

    if getattr(
        fit_result,
        "fitter",
        None,
    ) is None:
        raise ValueError(
            "fit_result must represent an individual completed "
            "spectral fit."
        )

    if getattr(
        fit_result,
        "src_range",
        None,
    ) is None:
        raise ValueError(
            "fit_result must contain a source interval."
        )

    statistic_name = str(
        fit_result.statistic_name
    ).lower()

    if statistic_name not in {
        "pstat",
        "pgstat",
    }:
        raise ValueError(
            "spectral_gof currently supports "
            "P-stat and PG-stat fits only."
        )

    model_name = str(
        model_name
    ).lower()

    fit_model_name = str(
        fit_result.model_name
    ).lower()

    if (
        fit_model_name
        != model_name
    ):
        raise ValueError(
            "model_name does not match fit_result.model_name: "
            f"{model_name!r} vs {fit_model_name!r}"
        )

    method = str(
        method
    ).lower().replace(
        "-",
        "_",
    )

    if method in {
        "auto",
        "default",
    }:
        if statistic_name == "pstat":
            method = "kaastra"
        else:
            method = "monte_carlo"

    if method == "mc":
        method = "monte_carlo"

    if method not in {
        "kaastra",
        "monte_carlo",
    }:
        raise ValueError(
            "method must be 'auto', 'kaastra', "
            "or 'monte_carlo'."
        )

    if (
        method == "kaastra"
        and statistic_name != "pstat"
    ):
        raise ValueError(
            "Kaastra GOF is valid for P-stat only. "
            "Use Monte Carlo GOF for PG-stat."
        )

    products = (
        _prepare_fit_products(
            session,
            burst_dir,
            fit_result,
        )
    )

    if method == "kaastra":
        return _run_kaastra(
            fit_result,
            model_name,
            products,
        )

    return _run_monte_carlo(
        fit_result,
        model_name,
        products,
        n_sims=n_sims,
        workers=workers,
        seed=seed,
        progress=progress,
    )


def print_summary(
    result,
):
    """Print a compact goodness-of-fit summary."""

    print(
        "\nSpectral goodness of fit"
    )

    print(
        f"Method:                "
        f"{result.method}"
    )

    print(
        f"Model:                 "
        f"{result.model_name}"
    )

    print(
        f"Observed statistic:    "
        f"{result.observed_statistic:.6f}"
    )

    if (
        result.degrees_of_freedom
        is not None
    ):
        print(
            f"Degrees of freedom:    "
            f"{result.degrees_of_freedom}"
        )

    if result.method == "kaastra":

        print(
            f"Expected statistic:    "
            f"{result.expected_statistic:.6f}"
        )

        print(
            f"Expected sigma:        "
            f"{result.statistic_sigma:.6f}"
        )

        print(
            f"z:                     "
            f"{result.z:.6f}"
        )

        if (
            result.p_value
            is not None
        ):
            print(
                f"Upper-tail p-value:    "
                f"{result.p_value:.6f}"
            )

        if (
            result.two_sided_p_value
            is not None
        ):
            print(
                f"Two-sided p-value:     "
                f"{result.two_sided_p_value:.6f}"
            )

        if (
            result.within_3sigma
            is not None
        ):
            print(
                f"|z| <= 3:              "
                f"{result.within_3sigma}"
            )

    elif (
        result.method
        == "monte_carlo"
    ):

        print(
            f"Optimizer:             "
            f"{result.optimizer}"
        )

        print(
            f"Simulations:           "
            f"{result.n_simulations}"
        )

        print(
            f"Successful fits:       "
            f"{result.successful_fits}"
        )

        print(
            f"Failed fits:           "
            f"{result.failed_fits}"
        )

        if (
            result.simulated_statistics
            is not None
            and result.simulated_statistics.size
            > 0
        ):
            print(
                f"Mean simulated stat:   "
                f"{result.mean_simulated_statistic:.6f}"
            )

            print(
                f"Median simulated stat: "
                f"{result.median_simulated_statistic:.6f}"
            )

            print(
                f"Std simulated stat:    "
                f"{result.std_simulated_statistic:.6f}"
            )

            print(
                f"Sim >= observed:       "
                f"{result.n_exceeding}"
            )

        if (
            result.p_value
            is None
        ):
            print(
                "GOF p-value:           "
                "not calculated "
                "(one or more refits failed)"
            )
        else:
            print(
                f"Upper-tail p-value:    "
                f"{result.p_value:.6f}"
            )

            print(
                f"Two-sided p-value:     "
                f"{result.two_sided_p_value:.6f}"
            )

            print(
                f"Within 3-sigma:        "
                f"{result.within_3sigma}"
            )

        print(
            f"Workers:               "
            f"{result.workers}"
        )

    print(
        f"Runtime:               "
        f"{result.runtime_seconds:.3f} s"
    )
