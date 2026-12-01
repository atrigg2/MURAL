"""Perform time-integrated and time-resolved spectral fitting for GBM data.

This module prepares detector-specific source spectra, response matrices, and
background models for spectral fitting with GDT. It supports power-law,
Comptonized, Band, blackbody, and double-blackbody models with C-stat, P-stat,
or PG-stat. The best-fit comparison considers power-law, Comptonized, and
Band models using fixed fit-statistic improvement thresholds.

TNC is the default optimizer. Time-integrated P-stat fits can optionally
retry with Nelder-Mead and save native GDT fitters. Optimizer convergence,
parameter quality, and goodness of fit are distinct diagnostics, not a
scientific certification. Results and plots are saved in the configured
analysis output directory.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple
import re
import shutil
from importlib.metadata import version
from uuid import uuid4
from hashlib import sha256

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


from gdt.core.plot.model import ModelFit
from gdt.core.binning.unbinned import bin_by_time
from gdt.core.spectra.fitting import (
    SpectralFitter,
    SpectralFitterCstat,
    SpectralFitterPstat,
    SpectralFitterPgstat,
)
from gdt.core.spectra.functions import (
    PowerLaw,
    Comptonized,
    Band,
    BlackBody,
    SuperFunction,
)

from .missions import get_adapter

from .config_loader import (
    load_burst_defaults,
    load_burst_spectral_config,
    save_burst_spectral_config,
    burst_spectral_config_path,
    burst_output_dir_from_data_dir,
    save_yaml_config,
)

@dataclass
class SpectralFitResult:

    """Store the products from a spectral-fitting analysis.

    Attributes:
        mode (str): Analysis mode, such as ``"time_integrated"`` or
            ``"time_resolved"``.
        model_name (str): Spectral model used for the fit.
        statistic_name (str): Fit statistic used by the spectral fitter.
        src_range ((float, float)): Source interval in seconds relative to the instrument trigger.
        detectors (list of str): Detector identifiers included in the fit.
        fitter (:class:`~gdt.core.spectra.fitting.SpectralFitter`):
            GDT spectral fitter for an individual fit.
        model (:class:`~gdt.core.spectra.functions.Function`):
            GDT spectral model associated with the fit.
        resolved_results (list, optional): Individual fit results for time-resolved analysis.
        parameters (list, optional): Best-fit parameter values and uncertainties.
        fluence (dict, optional): Photon- and energy-fluence estimates and uncertainties.
        gof (:class:`~mural.spectral_gof.SpectralGOFResult`, optional):
            Goodness-of-fit result for an individual spectral fit.
        optimizer_success (bool, optional): Numerical convergence flag; None
            if unavailable. This flag is not a goodness-of-fit assessment.
        optimizer_message (str, optional): Message returned by the optimizer.
        method_name (str, optional): Selected optimizer name for an individual fit.
        quality_flags (list of str, optional): Warnings about convergence, parameters, or fluence.
        plot_path (:class:`~pathlib.Path`, optional): Optimizer-specific diagnostic spectral plot.
        optimizer_attempts (dict, optional): Per-method diagnostics when fallback is enabled.
        selection_reason (str, optional): Reason for choosing the returned optimizer result.
        fallback_reason (str, optional): Reason for attempting Nelder-Mead, if attempted.
        fitter_archive (dict, optional): Native GDT archive paths and provenance, if requested.
    """

    mode: str
    model_name: str
    statistic_name: str
    src_range: Tuple[float, float]
    detectors: List[str]
    fitter: Any
    model: Any
    resolved_results: Any = None
    parameters: Any = None
    fluence: Any = None
    gof: Any = None
    method_name: str = None
    quality_flags: Any = None
    optimizer_success: bool = None
    optimizer_message: str = None
    plot_path: Any = None
    optimizer_attempts: Any = None
    selection_reason: str = None
    fallback_reason: str = None
    fitter_archive: Any = None


def _get_model(model: str):

    """Return the requested spectral model instance and canonical name.

    Args:
        model (str): Spectral model name.

    Returns:
        tuple: GDT spectral model instance and normalized model name.

    Raises:
        ValueError: If the requested model is unsupported.
    """

    model = model.lower()

    if model == "powerlaw":
        return PowerLaw(), "powerlaw"

    elif model == "comptonized":
        return Comptonized(), "comptonized"

    elif model == "band":
        return Band(), "band"

    elif model == "blackbody":
        return BlackBody(), "blackbody"

    elif model == "double_blackbody":
        double_blackbody = SuperFunction.add(
            BlackBody(),
            BlackBody(),
        )

        # Use distinct starting temperatures for the two components while
        # leaving all four SuperFunction parameters free.
        double_blackbody.default_values = [
            0.01, 30.0,
            0.01, 60.0,
        ]

        return double_blackbody, "double_blackbody"

    else:
        raise ValueError(
            "model must be one of: "
            "'powerlaw', 'comptonized', 'band', 'blackbody', "
            "'double_blackbody', 'best_fit'"
        )


def _get_fitter_class(statistic: str):

    """Return the spectral fitter class for a requested statistic.

    Args:
        statistic (str): Fit statistic name.

    Returns:
        tuple: GDT fitter class and normalized statistic name.

    Raises:
        ValueError: If the requested statistic is unsupported.
    """

    statistic = statistic.lower()

    if statistic == "cstat":
        return SpectralFitterCstat, "cstat"

    elif statistic == "pstat":
        return SpectralFitterPstat, "pstat"

    elif statistic == "pgstat":
        return SpectralFitterPgstat, "pgstat"

    else:
        raise ValueError(
            "statistic must be one of: 'cstat', 'pstat', 'pgstat'"
        )

def _get_fit_method(method: str):
    """Return the canonical optimizer name and fitting options.

    Args:
        method (str): Requested scipy.optimize.minimize method.

    Returns:
        tuple: Canonical method name and optimizer-options dictionary.

    Raises:
        ValueError: If the requested optimizer is unsupported.
    """

    method_key = method.strip().lower().replace("_", "-")

    if method_key == "nelder-mead":
        return "Nelder-Mead", {
            "maxiter": 10000,
        }

    elif method_key == "tnc":
        return "TNC", {
            "maxfun": 10000,
        }

    elif method_key == "slsqp":
        return "SLSQP", {
            "maxiter": 10000,
        }

    else:
        raise ValueError(
            "method must be one of: "
            "'Nelder-Mead', 'TNC', 'SLSQP'"
        )


def _load_detector_collections(burst_dir: Path, use_bgo: bool = True,
                               detector_specs=None):
    """Load exactly the mission-selected detector files and responses.

    `detector_specs` is the primary interface. The inventory-based fallback
    supports legacy direct callers but never selects CTIME responses.
    """
    from .missions.fermi_gbm.inventory import inventory_detectors
    from .missions.fermi_gbm.adapter import build_detector_specs
    from .missions.fermi_gbm.settings import GBM_NAI_DETECTORS, GBM_BGO_DETECTORS

    if detector_specs is None:
        inventory = inventory_detectors(Path(burst_dir))
        order = [name for name in GBM_NAI_DETECTORS + GBM_BGO_DETECTORS
                 if name in inventory]
        detector_specs = build_detector_specs(inventory, order)

    specs = list(detector_specs)
    if not use_bgo:
        specs = [spec for spec in specs if spec.background_group != "bgo"]
    if not specs:
        raise RuntimeError("No selected detectors for spectral analysis")

    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate selected spectral detectors")

    adapter = get_adapter(specs[0])
    if any((spec.mission, spec.instrument) !=
           (specs[0].mission, specs[0].instrument) for spec in specs):
        raise ValueError("A spectral fit must use one registered mission adapter")
    return adapter.open_spectral_collections(specs)



def _time_integrated_interval_from_bb(session) -> Tuple[float, float]:

    """Return the Bayesian-Block-defined interval for integrated fitting.

    Args:
        session (dict): Shared analysis state containing the Bayesian-Blocks
            result.

    Returns:
        tuple: Start and stop times in seconds for the integrated source
            interval.

    Raises:
        ValueError: If no Bayesian-Blocks result is available.
        RuntimeError: If the Bayesian-Blocks result does not contain enough
            edges to define an interior source interval.
    """

    bb_result = session["bb_result"]
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for spectral fitting.")

    edges = np.asarray(bb_result.edges, dtype=float)
    if len(edges) < 3:
        raise RuntimeError("Bayesian Blocks must provide at least 3 edges for an integrated interval.")

    # Exclude the first and last Bayesian Blocks when defining the integrated
    # source interval, consistent with the timing-analysis burst convention.
    return float(edges[1]), float(edges[-2])


def _plot_time_integrated_fit(session, fitter, src_range, model_name, statistic_name,
                              method_name=None):

    """Create and save a diagnostic spectral-fit plot.

    Args:
        session (dict): Shared analysis state containing the preprocessing
            result and burst-data location.
        fitter: Completed GDT spectral fitter.
        src_range: Source time interval in seconds.
        model_name (str): Spectral model name used in the fit.
        statistic_name (str): Fit statistic name used in the fit.

    Returns:
        pathlib.Path: Path to the saved spectral-fit figure.
    """

    prep = session["prep"]
    cfg = prep.config

    burst_name = Path(cfg.burst_dir).parent.name

    # Save plots beside the actual burst dataset rather than under a shared
    # hard-coded output root, preserving per-dataset output isolation.
    burst_root = burst_output_dir_from_data_dir(cfg.burst_dir)
    outdir = (
        burst_root
        / "spectral_fit_plots"
        / statistic_name
        / model_name
    )
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / f"{burst_name}_{model_name}_{statistic_name}_({src_range[0]:.6f}_{src_range[1]:.6f}).png"

    if method_name is not None:
        outfile = outfile.with_name(f"{outfile.stem}_{method_name}{outfile.suffix}")

    modelplot = ModelFit(fitter=fitter, interactive=True)

    # modelplot.ax.set_ylim(1e-4, 1e2)
    # modelplot.ax.set_xlim(0, 2000)

    modelplot.ax.set_ylabel('Rate [counts s$^{-1}$ keV$^{-1}$]', fontsize=14)
    modelplot.ax.yaxis.set_major_locator(ticker.LogLocator(base=10, numticks=4))
    modelplot.ax.set_xlabel('Energy [keV]', fontsize=14)
    modelplot.ax.tick_params(axis='both', length=7, width=2, labelsize=12)

    plt.ylabel('Residuals [sigma]', fontsize=14)
    plt.xlabel('Energy [keV]', fontsize=14)
    plt.yticks(fontsize=12)
    plt.xticks(fontsize=12)

    modelplot.fig.suptitle(
        f'{burst_name}  {model_name} : ({src_range[0]:.6f}, {src_range[1]:.6f})',
        fontsize=16
    )

    modelplot.fig.tight_layout()
    modelplot.fig.savefig(outfile, dpi=500)
    plt.close(modelplot.fig)

    print(f"Saved spectral fit plot: {outfile}")

    return outfile

def _time_resolved_intervals_from_bb(session) -> List[Tuple[float, float]]:

    """Build time-resolved source intervals from interior Bayesian Blocks.

    Args:
        session (dict): Shared analysis state containing the Bayesian-Blocks
            result.

    Returns:
        list[tuple]: Consecutive source intervals in seconds defined by the
            interior Bayesian-Block edges.

    Raises:
        ValueError: If no Bayesian-Blocks result is available.
        RuntimeError: If too few Bayesian-Block edges are available to define
            time-resolved intervals.
    """

    bb_result = session["bb_result"]
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for time-resolved spectral fitting.")

    edges = np.asarray(bb_result.edges, dtype=float)
    if len(edges) < 4:
        raise RuntimeError("Bayesian Blocks must provide at least 4 edges for time-resolved BB intervals.")

    # Restrict time-resolved fitting to the interior Bayesian-Block edges that
    # define the detected burst interval used by the integrated analysis.
    burst_edges = edges[1:-1]
    intervals = [(float(burst_edges[i]), float(burst_edges[i + 1])) for i in range(len(burst_edges) - 1)]
    return intervals


def _time_resolved_intervals_from_user_input(session, interval_input) -> List[Tuple[float, float]]:

    """Build time-resolved source intervals from user-defined settings.

    Args:
        session (dict): Shared analysis state used to determine the full
            Bayesian-Block-defined source interval.
        interval_input (dict): User interval settings defining either a fixed
            bin width or explicit manual bin edges.

    Returns:
        list[tuple]: User-defined source intervals in seconds.

    Raises:
        ValueError: If interval settings are missing, invalid, non-positive,
            non-monotonic, or use an unsupported interval mode.
    """

    if interval_input is None:
        raise ValueError("interval_input is required when interval_mode='user_intervals'.")

    t100_start, t100_stop = _time_integrated_interval_from_bb(session)

    user_interval_mode = interval_input.get("user_interval_mode")

    if user_interval_mode == "bin_width":
        bin_width = float(interval_input["bin_width"])
        if bin_width <= 0:
            raise ValueError("bin_width must be positive.")

        intervals = []
        current_start = t100_start

        while current_start < t100_stop:
            current_stop = current_start + bin_width

            # Clip the final interval to the detected burst boundary rather than
            # extending a partial user-defined bin beyond the fitted source span.
            if current_stop > t100_stop:
                current_stop = t100_stop

            intervals.append((float(current_start), float(current_stop)))
            current_start = current_stop

        return intervals

    elif user_interval_mode == "manual_edges":
        edges = [float(x) for x in interval_input["bin_edges"]]

        if len(edges) < 2:
            raise ValueError("At least two bin edges are required.")

        if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
            raise ValueError("Bin edges must be strictly increasing.")

        intervals = [(float(edges[i]), float(edges[i + 1])) for i in range(len(edges) - 1)]
        return intervals

    else:
        raise ValueError(
            "user_interval_mode must be one of: 'bin_width', 'manual_edges'"
        )


def _build_time_resolved_intervals(
    session,
    interval_mode: str,
    interval_input=None,
) -> List[Tuple[float, float]]:

    """Dispatch construction of time-resolved spectral intervals.

    Args:
        session (dict): Shared analysis state.
        interval_mode (str): Interval source, either ``"bb_intervals"`` or
            ``"user_intervals"``.
        interval_input (dict, optional): User-defined interval settings when
            ``interval_mode`` is ``"user_intervals"``.

    Returns:
        list[tuple]: Source intervals in seconds for time-resolved fitting.

    Raises:
        ValueError: If the requested interval mode is unsupported.
    """

    interval_mode = interval_mode.lower()

    if interval_mode == "bb_intervals":
        return _time_resolved_intervals_from_bb(session)

    elif interval_mode == "user_intervals":
        return _time_resolved_intervals_from_user_input(session, interval_input)

    else:
        raise ValueError(
            "interval_mode must be one of: 'bb_intervals', 'user_intervals'"
        )


def _print_fit_parameters(fitter, spectral_model, confidence_level=0.9):

    """Print and serialize best-fit spectral parameters and uncertainties.

    Args:
        fitter: Completed GDT spectral fitter.
        spectral_model: Spectral model associated with the fit.
        confidence_level (float): Confidence level used for asymmetric
            parameter uncertainties.

    Returns:
        list[dict]: Parameter records containing values, metadata, and
            asymmetric uncertainties when available.
    """

    param_info = getattr(spectral_model, "param_list", None)

    # GDT gives identical parameter labels to repeated components in a
    # SuperFunction. Give the two blackbody components distinct labels for
    # console output and serialized fit records without modifying the model.
    if (
        isinstance(spectral_model, SuperFunction)
        and getattr(spectral_model, "num_components", 1) == 2
        and param_info is not None
        and [item[0] for item in param_info] == [
            "BlackBody: A",
            "BlackBody: kT",
            "BlackBody: A",
            "BlackBody: kT",
        ]
    ):
        param_info = [
            ("BlackBody 1: A", param_info[0][1], param_info[0][2]),
            ("BlackBody 1: kT", param_info[1][1], param_info[1][2]),
            ("BlackBody 2: A", param_info[2][1], param_info[2][2]),
            ("BlackBody 2: kT", param_info[3][1], param_info[3][2]),
        ]

    try:
        asym_errors = fitter.asymmetric_errors(cl=confidence_level)
    except Exception as exc:
        asym_errors = None
        print(
            f"Warning: could not calculate {confidence_level:.0%} "
            f"asymmetric parameter uncertainties: {exc}"
        )

    print(f"Best-fit parameters with {confidence_level:.0%} asymmetric uncertainties:")

    parameter_records = []

    for i, value in enumerate(fitter.parameters):
        if param_info is not None and i < len(param_info):
            name, unit, description = param_info[i]
        else:
            name = f"par[{i}]"
            unit = ""
            description = ""

        unit_text = f" {unit}" if unit else ""
        description_text = f" ({description})" if description else ""

        if asym_errors is not None and i < len(asym_errors):
            err_minus = abs(float(asym_errors[i][0]))
            err_plus = abs(float(asym_errors[i][1]))

            print(
                f"  {name} = {float(value):.6g} "
                f"-{err_minus:.6g} +{err_plus:.6g}"
                f"{unit_text}{description_text}"
            )
        else:
            print(
                f"  {name} = {float(value):.6g}"
                f"{unit_text}{description_text}"
            )

        record = {
            "name": name,
            "value": float(value),
            "unit": unit,
            "description": description,
        }

        if asym_errors is not None and i < len(asym_errors):
            record["err_minus"] = err_minus
            record["err_plus"] = err_plus
            record["confidence_level"] = float(confidence_level)
        else:
            record["err_minus"] = None
            record["err_plus"] = None
            record["confidence_level"] = float(confidence_level)

        parameter_records.append(record)

    return parameter_records


def _get_optimizer_convergence(fitter):
    """Return GDT's optimizer status and message (not a GOF assessment)."""
    success = getattr(fitter, "success", None)
    message = getattr(fitter, "message", None)
    return (
        None if success is None else bool(success),
        None if message is None else str(message),
    )


def _spectral_fit_quality_flags(
    parameters, fluence, fit_energy_max=None, *,
    fit_energy_min=None, spectral_model=None,
):
    """Flag suspicious fits without rejecting or automatically refitting them.

    GDT model bounds are consulted for *free* parameters only. These are
    diagnostic flags, not claims about calibrated confidence intervals or GOF.
    Existing uncertainty and sampled-fluence checks are unchanged.
    """
    flags = []

    def add(flag):
        if flag not in flags:
            flags.append(flag)

    # GDT's fitted parameter vector contains only the free model parameters.
    # Exclude fixed parameters (e.g., Comptonized Epiv) before matching bounds.
    free_bounds = []
    if spectral_model is not None:
        free = getattr(spectral_model, "free", None)
        lower = getattr(spectral_model, "min_values", None)
        upper = getattr(spectral_model, "max_values", None)
        if (free is not None and lower is not None and upper is not None
                and len(free) == len(lower) == len(upper)):
            free_bounds = [
                (lo, hi) for is_free, lo, hi in zip(free, lower, upper)
                if is_free
            ]
    if len(free_bounds) != len(parameters or []):
        free_bounds = []  # Never associate a bound with the wrong parameter.

    for i, param in enumerate(parameters or []):
        name = str(param.get("name", "parameter"))
        value = param.get("value")
        if value is None or not np.isfinite(float(value)):
            add("nonfinite_parameter_value")
        if name == "Epeak" and value is not None:
            value = float(value)
            if value <= 0:
                add("nonpositive_epeak")
            if (fit_energy_min is not None and np.isfinite(value)
                    and value < float(fit_energy_min)):
                add("epeak_below_fit_band")
            if (fit_energy_max is not None and np.isfinite(value)
                    and value > 100.0 * float(fit_energy_max)):
                add("epeak_far_above_fit_band")

        if free_bounds and value is not None and np.isfinite(float(value)):
            lo, hi = free_bounds[i]
            if np.isfinite(float(lo)) and np.isclose(
                float(value), float(lo), rtol=1e-7, atol=1e-12,
            ):
                add(f"parameter_at_lower_bound:{name}")
            if np.isfinite(float(hi)) and np.isclose(
                float(value), float(hi), rtol=1e-7, atol=1e-12,
            ):
                add(f"parameter_at_upper_bound:{name}")

        for field in ("err_minus", "err_plus"):
            error = param.get(field)
            if error is None:
                add("missing_parameter_uncertainty")
            elif not np.isfinite(float(error)) or float(error) < 0:
                add("invalid_parameter_uncertainty")

    if fluence is None:
        add("fluence_unavailable")
    else:
        for kind in ("photon", "energy"):
            field = f"{kind}_fluence"
            value = fluence.get(field)
            if value is None or not np.isfinite(float(value)) or float(value) <= 0:
                add("invalid_fluence")
            for suffix in ("err_minus", "err_plus"):
                error = fluence.get(f"{field}_{suffix}")
                if error is None or not np.isfinite(float(error)) or float(error) < 0:
                    add("invalid_fluence_uncertainty")

    return flags


def _print_spectral_quality_warning(flags, method_name):
    """Surface suspicious fit results with an actionable alternative method."""
    if not flags:
        return
    alternatives = ", ".join(
        name for name in ("Nelder-Mead", "TNC", "SLSQP")
        if name != method_name
    )
    print("\nWARNING: Spectral fit may be unconstrained or unreliable.")
    print("  Flags: " + ", ".join(flags))
    print(f"  Consider repeating with another optimizer ({alternatives})")
    print("  and compare fit statistic, parameters, and uncertainties.")
    print("  This fit is not certified.")


def _print_fluence(
    fitter,
    src_range,
    energy_range,
    confidence_level=0.9,
    num_samples=10000,
):

    """Estimate and print photon and energy fluence from fit samples.

    Args:
        fitter: Completed GDT spectral fitter.
        src_range: Source time interval in seconds.
        energy_range: Energy interval in keV over which flux is sampled.
        confidence_level (float): Confidence level for reported intervals.
        num_samples (int): Number of flux samples used for the estimate.

    Returns:
        dict or None: Fluence estimates and asymmetric uncertainties, or
            ``None`` if the interval is invalid or sampling fails.
    """

    duration = float(src_range[1] - src_range[0])

    if duration <= 0:
        print("Warning: source interval duration is non-positive; fluence not calculated.")
        return None

    # Use equal-tailed percentiles around the median to report the requested
    # confidence interval from the sampled flux distribution.
    low_pct = 50.0 * (1.0 - confidence_level)
    high_pct = 100.0 - low_pct

    try:
        photon_flux_samples = np.asarray(
            fitter.sample_flux(
                energy_range,
                num_samples=num_samples,
                energy=False,
            ),
            dtype=float,
        )

        energy_flux_samples = np.asarray(
            fitter.sample_flux(
                energy_range,
                num_samples=num_samples,
                energy=True,
            ),
            dtype=float,
        )

    except Exception as exc:
        print(f"Warning: could not calculate fluence samples: {exc}")
        return None

    # Convert sampled fluxes to fluence by integrating over the fitted source
    # interval duration; the spectral shape is assumed constant over that interval.
    photon_fluence_samples = photon_flux_samples * duration
    energy_fluence_samples = energy_flux_samples * duration

    photon_fluence = float(np.median(photon_fluence_samples))
    photon_lo = float(np.percentile(photon_fluence_samples, low_pct))
    photon_hi = float(np.percentile(photon_fluence_samples, high_pct))

    energy_fluence = float(np.median(energy_fluence_samples))
    energy_lo = float(np.percentile(energy_fluence_samples, low_pct))
    energy_hi = float(np.percentile(energy_fluence_samples, high_pct))

    photon_err_minus = photon_fluence - photon_lo
    photon_err_plus = photon_hi - photon_fluence

    energy_err_minus = energy_fluence - energy_lo
    energy_err_plus = energy_hi - energy_fluence

    print(f"Fluence over {energy_range[0]:.1f}-{energy_range[1]:.1f} keV:")
    print(
        f"  Photon fluence = {photon_fluence:.6g} "
        f"-{photon_err_minus:.6g} +{photon_err_plus:.6g} ph/cm^2"
    )
    print(
        f"  Energy fluence = {energy_fluence:.6e} "
        f"-{energy_err_minus:.6e} +{energy_err_plus:.6e} erg/cm^2"
    )

    return {
        "energy_range": energy_range,
        "duration": duration,
        "confidence_level": confidence_level,
        "photon_fluence": photon_fluence,
        "photon_fluence_err_minus": photon_err_minus,
        "photon_fluence_err_plus": photon_err_plus,
        "energy_fluence": energy_fluence,
        "energy_fluence_err_minus": energy_err_minus,
        "energy_fluence_err_plus": energy_err_plus,
    }


def _range_to_yaml(src_range):

    """Convert a source interval into a YAML-safe list.

    Args:
        src_range: Two-element source time interval in seconds, or ``None``.

    Returns:
        list or None: Rounded interval bounds suitable for YAML serialization,
            or ``None`` when no interval is provided.
    """

    if src_range is None:
        return None

    return [round(float(src_range[0]), 6), round(float(src_range[1]), 6)]


def _fluence_to_yaml(fluence):

    """Convert fluence results into YAML-serializable values.

    Args:
        fluence: Fluence result mapping containing Python or NumPy values.

    Returns:
        dict or None: YAML-safe fluence mapping, or ``None`` when no fluence
            result is available.
    """

    if fluence is None:
        return None

    out = {}

    for key, value in fluence.items():
        if isinstance(value, tuple):
            out[key] = [float(x) for x in value]
        elif isinstance(value, list):
            out[key] = [float(x) for x in value]
        elif isinstance(value, np.ndarray):
            out[key] = value.astype(float).tolist()
        elif isinstance(value, (np.floating, np.integer)):
            out[key] = float(value)
        else:
            out[key] = value

    return out


def _gof_to_yaml(gof):
    """Convert a spectral GOF result into YAML-safe summary values."""

    if gof is None:
        return None

    out = {
        "method": gof.method,
        "observed_statistic": float(
            gof.observed_statistic
        ),
        "degrees_of_freedom": (
            int(gof.degrees_of_freedom)
            if gof.degrees_of_freedom is not None
            else None
        ),
        "n_channels": (
            int(gof.n_channels)
            if gof.n_channels is not None
            else None
        ),
        "p_value": (
            float(gof.p_value)
            if gof.p_value is not None
            else None
        ),
        "two_sided_p_value": (
            float(gof.two_sided_p_value)
            if gof.two_sided_p_value is not None
            else None
        ),
        "within_3sigma": (
            bool(gof.within_3sigma)
            if gof.within_3sigma is not None
            else None
        ),
        "runtime_seconds": float(
            gof.runtime_seconds
        ),
    }

    if gof.method == "kaastra":
        out.update(
            {
                "expected_statistic": float(
                    gof.expected_statistic
                ),
                "statistic_variance": float(
                    gof.statistic_variance
                ),
                "statistic_sigma": float(
                    gof.statistic_sigma
                ),
                "z": float(
                    gof.z
                ),
            }
        )

    elif gof.method == "monte_carlo":
        mean_statistic = (
            gof.mean_simulated_statistic
        )

        median_statistic = (
            gof.median_simulated_statistic
        )

        std_statistic = (
            gof.std_simulated_statistic
        )

        out.update(
            {
                "n_simulations": int(
                    gof.n_simulations
                ),
                "n_exceeding": int(
                    gof.n_exceeding
                ),
                "successful_fits": int(
                    gof.successful_fits
                ),
                "failed_fits": int(
                    gof.failed_fits
                ),
                "optimizer": gof.optimizer,
                "workers": int(
                    gof.workers
                ),
                "seed": int(
                    gof.seed
                ),
                "mean_simulated_statistic": (
                    float(mean_statistic)
                    if np.isfinite(mean_statistic)
                    else None
                ),
                "median_simulated_statistic": (
                    float(median_statistic)
                    if np.isfinite(median_statistic)
                    else None
                ),
                "std_simulated_statistic": (
                    float(std_statistic)
                    if np.isfinite(std_statistic)
                    else None
                ),
            }
        )

    return out


def _print_gof_comparison(results):
    """Print absolute GOF results and return the best GOF result."""

    print("\nAbsolute goodness-of-fit comparison")

    print(
        f"{'Model':18s} "
        f"{'Method':14s} "
        f"{'two-sided p':>13s} "
        f"{'3-sigma OK':>11s}"
    )

    comparable = []

    for result in results:
        gof = result.gof

        if (
            gof is None
            or gof.two_sided_p_value is None
        ):
            print(
                f"{result.model_name:18s} "
                f"{'unavailable':14s} "
                f"{'--':>13s} "
                f"{'--':>11s}"
            )
            continue

        two_sided_p = float(
            gof.two_sided_p_value
        )

        print(
            f"{result.model_name:18s} "
            f"{gof.method:14s} "
            f"{two_sided_p:13.6f} "
            f"{str(gof.within_3sigma):>11s}"
        )

        comparable.append(
            (
                two_sided_p,
                result,
            )
        )

    if not comparable:
        print(
            "Best absolute GOF model: unavailable"
        )
        return None

    best_result = max(
        comparable,
        key=lambda item: item[0],
    )[1]

    print(
        f"Best absolute GOF model: "
        f"{best_result.model_name}"
    )

    return best_result


def _save_spectral_fit_config(
    session,
    analysis_mode,
    model_name,
    statistic_name,
    method_name,
    fit_options,
    src_range,
    detectors,
    fitter,
    parameters,
    fluence,
    gof,
    plot_path,
    quality_flags=None,
    optimizer_success=None,
    optimizer_message=None,
    optimizer_attempts=None,
    selection_reason=None,
    fallback_reason=None,
    fitter_archive=None,
):

    """Save one spectral-fit result to the burst spectral configuration.

    Args:
        session (dict): Shared analysis state containing preprocessing
            configuration and burst-data paths.
        analysis_mode (str): Spectral-analysis mode for the saved fit.
        model_name (str): Spectral model used for the fit.
        statistic_name (str): Fit statistic used for the fit.
        src_range: Source time interval in seconds.
        detectors: Detector identifiers included in the fit.
        fitter: Completed GDT spectral fitter.
        parameters: Serialized best-fit parameter records.
        fluence: Fluence estimates and uncertainties.
        plot_path: Path to the saved diagnostic fit plot.
    """

    prep = session["prep"]
    cfg = prep.config
    burst_dir = Path(cfg.burst_dir)
    bb_edges = np.asarray(session["bb_result"].edges, dtype=float)

    spectral_config = load_burst_spectral_config(burst_dir)

    if spectral_config is None:
        spectral_config = {}

    spectral_config[analysis_mode] = spectral_config.get(analysis_mode, {})
    spectral_config[analysis_mode]["fits"] = spectral_config[analysis_mode].get("fits", [])

    fit_record = {
        "analysis_mode": analysis_mode,
        "model": model_name,
        "statistic": statistic_name,
        "method": method_name,
        "fit_options": dict(fit_options),
        "optimizer_success": optimizer_success,
        "optimizer_message": optimizer_message,
        "source_interval": _range_to_yaml(src_range),
        "background_intervals": [
            [float(cfg.bkg_t0), float(bb_edges[1]) - 0.5],
            [float(bb_edges[-2]) + 0.5, float(cfg.bkg_t1)],
        ],
        "detectors": list(detectors),
        "energy_ranges": {
            "nai": [float(cfg.nai_emin), float(cfg.nai_emax)],
            "bgo": [float(cfg.bgo_emin), float(cfg.bgo_emax)],
        },
        "fit_statistic": float(fitter.statistic) if fitter is not None else None,
        "dof": int(fitter.dof) if fitter is not None else None,
        "parameters": parameters,
        "fluence": _fluence_to_yaml(fluence),
        "quality_flags": list(quality_flags or []),
        "quality_suggestion": (
            "Try another spectral fit method and compare fit statistic, "
            "parameters, and uncertainties."
            if quality_flags else None
        ),
        "goodness_of_fit": _gof_to_yaml(gof),
        "plot": str(plot_path) if plot_path is not None else None,
    }

    background_settings = getattr(session.get("bkgd_fit"), "fit_settings", None)
    if background_settings and background_settings.get("strategy") in (
            "explicit_fit_ranges", "adaptive_bb_exclusion"):
        # Actual fitted intervals are group-specific, not BB-derived estimates.
        fit_record.pop("background_intervals", None)
        fit_record["background_fit_settings"] = background_settings
        fit_record["time_reference"] = "trigger_relative_seconds"
        fit_record["event_t0"] = float(prep.event_t0)

    if optimizer_attempts is not None:
        fit_record.update({
            "optimizer_attempts": optimizer_attempts,
            "fallback_attempted": "Nelder-Mead" in optimizer_attempts,
            "fallback_reason": fallback_reason,
            "selection_reason": selection_reason,
            "selected_method": method_name if fitter is not None else None,
        })

    if fitter_archive is not None:
        fit_record["fitter_archive"] = fitter_archive
        # A separate, versioned copy remains available even if later fits
        # modify the ordinary spectral configuration and canonical plot.
        save_yaml_config(fitter_archive["manifest"], fit_record)

    spectral_config[analysis_mode]["fits"].append(fit_record)

    save_burst_spectral_config(burst_dir, spectral_config)
    print(f"Saved burst spectral config: {burst_spectral_config_path(burst_dir)}")


def _save_best_fit_comparison_config(
    session,
    analysis_mode,
    src_range,
    statistic_name,
    powerlaw_result,
    comptonized_result,
    band_result,
    selected_result,
    best_gof_result,
    delta_pl_comp,
    delta_comp_band,
):

    """Save a best-fit model comparison to the spectral configuration.

    Args:
        session (dict): Shared analysis state containing preprocessing
            configuration and burst-data paths.
        analysis_mode (str): Spectral-analysis mode for the comparison.
        src_range: Source time interval in seconds.
        statistic_name (str): Fit statistic used for model comparison.
        powerlaw_result (SpectralFitResult): Power-law fit result.
        comptonized_result (SpectralFitResult): Comptonized fit result.
        band_result (SpectralFitResult): Band fit result.
        selected_result (SpectralFitResult): Preferred model fit result.
        delta_pl_comp (float): Fit-statistic improvement from power law to
            Comptonized.
        delta_comp_band (float): Fit-statistic improvement from Comptonized
            to Band.
    """

    prep = session["prep"]
    cfg = prep.config
    burst_dir = Path(cfg.burst_dir)

    spectral_config = load_burst_spectral_config(burst_dir)

    if spectral_config is None:
        spectral_config = {}

    spectral_config[analysis_mode] = spectral_config.get(analysis_mode, {})
    spectral_config[analysis_mode]["best_fit_comparisons"] = (
        spectral_config[analysis_mode].get("best_fit_comparisons", [])
    )

    comparison_record = {
        "analysis_mode": analysis_mode,
        "statistic": statistic_name,
        "source_interval": _range_to_yaml(src_range),
        "candidates": {
            "powerlaw": {
                "optimizer_success": powerlaw_result.optimizer_success,
                "optimizer_message": powerlaw_result.optimizer_message,
                "fit_statistic": float(powerlaw_result.fitter.statistic),
                "dof": int(powerlaw_result.fitter.dof),
                "goodness_of_fit": _gof_to_yaml(
                    powerlaw_result.gof
                ),
            },
            "comptonized": {
                "optimizer_success": comptonized_result.optimizer_success,
                "optimizer_message": comptonized_result.optimizer_message,
                "fit_statistic": float(comptonized_result.fitter.statistic),
                "dof": int(comptonized_result.fitter.dof),
                "goodness_of_fit": _gof_to_yaml(
                    comptonized_result.gof
                ),
            },
            "band": {
                "optimizer_success": band_result.optimizer_success,
                "optimizer_message": band_result.optimizer_message,
                "fit_statistic": float(band_result.fitter.statistic),
                "dof": int(band_result.fitter.dof),
                "goodness_of_fit": _gof_to_yaml(
                    band_result.gof
                ),
            },
        },
        "delta_stat": {
            "powerlaw_to_comptonized": float(delta_pl_comp),
            "comptonized_to_band": float(delta_comp_band),
        },
        "selection_thresholds": {
            "powerlaw_to_comptonized": 8.58,
            "comptonized_to_band": 11.83,
        },
        "selected_model": selected_result.model_name,
        "best_absolute_gof_model": (
            best_gof_result.model_name
            if best_gof_result is not None
            else None
        ),
    }

    spectral_config[analysis_mode]["best_fit_comparisons"].append(comparison_record)

    save_burst_spectral_config(burst_dir, spectral_config)
    print(f"Saved best-fit comparison: {burst_spectral_config_path(burst_dir)}")


def _fit_time_integrated_single_model(
    session,
    model: str,
    statistic: str,
    src_range: Tuple[float, float] = None,
    method: str = "TNC",
    fluence_energy_range=None,
    optimizer_fallback=False,
    save_fitters=False,
) -> SpectralFitResult:

    """Fit one spectral model over a single source interval.

    Args:
        session (dict): Shared analysis state containing preprocessing and
            Bayesian-Blocks results.
        model (str): Spectral model to fit.
        statistic (str): Fit statistic to use.
        src_range (tuple, optional): Trigger-relative source interval in seconds.
            If omitted, the integrated Bayesian-Block interval is used.
        method (str): Initial optimizer, default TNC.
        fluence_energy_range ((float, float), optional): Fluence integration
            bounds in keV. Default is None (use the configured energy limits).
        optimizer_fallback (bool, optional): If True, retry an unsuccessful
            TNC attempt with Nelder-Mead. Default is False.
        save_fitters (bool, optional): If True, save native GDT fitters and
            provenance. Default is False.

    Returns:
        SpectralFitResult: Completed fit, parameter estimates, fluence, and
            associated metadata.

    Raises:
        ValueError: If required session products are missing or an unsupported
            model or statistic is requested.
        RuntimeError: If required detector data or responses cannot be loaded.
    """

    prep = session["prep"]
    bb_result = session["bb_result"]

    if prep is None:
        raise ValueError("session['prep'] is required for spectral fitting.")
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for spectral fitting.")

    cfg = prep.config
    burst_dir = Path(cfg.burst_dir)

    spectral_model, model_name = _get_model(model)
    fitter_class, statistic_name = _get_fitter_class(statistic)
    method_name, _ = _get_fit_method(method)

    analysis_mode = "time_resolved" if src_range is not None else "time_integrated"

    if src_range is None:
        src_range = _time_integrated_interval_from_bb(session)
    detectors, tte_files, rsp_files = _load_detector_collections(
        burst_dir,
        use_bgo=cfg.use_bgo,
        detector_specs=prep.detector_specs,
    )

    print("Time-integrated spectral analysis")
    print(f"Model:     {model_name}")
    print(f"Statistic: {statistic_name}")
    print(f"Method:    {method_name}")
    print(f"Interval:  ({src_range[0]:.6f}, {src_range[1]:.6f})")
    print(f"Detectors: {', '.join(detectors)}")

    # The mission adapter constructs each detector's PHA and DRM with the
    # corresponding DetectorSpec.energy_range, not global NaI/BGO defaults.
    selected_specs = [spec for spec in prep.detector_specs
                      if spec.name in detectors]
    if [spec.name for spec in selected_specs] != list(detectors):
        raise ValueError("Spectral detector order is inconsistent with preprocessing")
    phas, rsps = get_adapter(selected_specs[0]).build_spectral_fit_products(
        selected_specs, tte_files, rsp_files,
        src_range=src_range,
        background_range=(cfg.bkg_t0, cfg.bkg_t1),
        event_t0=prep.event_t0,
        bin_rate=bb_result.dt,
    )

    bkgd_result = session.get("bkgd_fit")
    if bkgd_result is None:
        raise ValueError("session['bkgd_fit'] is required for spectral fitting.")
    detector_backgrounds = bkgd_result.detector_backgrounds
    missing_backgrounds = [d for d in detectors if d.lower() not in detector_backgrounds]
    if missing_backgrounds:
        raise RuntimeError(
            "Detector-specific background models are unavailable for: "
            + ", ".join(missing_backgrounds)
        )
    bkgds = [detector_backgrounds[d.lower()] for d in detectors]

    # Preserve the historical default for existing callers, while allowing
    # validation to report fluence in a fixed, independent energy band.
    default_fluence_emax = cfg.bgo_emax if cfg.use_bgo else cfg.nai_emax
    energy_range = (
        (cfg.nai_emin, default_fluence_emax)
        if fluence_energy_range is None else fluence_energy_range
    )
    energy_range = tuple(float(value) for value in energy_range)
    if (len(energy_range) != 2 or
            not np.all(np.isfinite(energy_range)) or
            energy_range[0] <= 0 or energy_range[1] <= energy_range[0]):
        raise ValueError("fluence_energy_range must be (positive_min, larger_max)")

    completed_fits = {}

    def attempt(name):
        # Independent model initialization, as in the validated standalone.
        attempt_model = spectral_model if name == method_name else _get_model(model)[0]
        _, options = _get_fit_method(name)
        result = _fit_prepared_model(
            session, analysis_mode, model_name, statistic_name, name, options,
            src_range, detectors, fitter_class, attempt_model, phas, bkgds, rsps,
            selected_specs, energy_range,
        )
        if save_fitters and result is not None:
            completed_fits[name] = result
        return result

    attempts = None
    reason = fallback_reason = None
    if optimizer_fallback:
        fit_result, attempts, reason, fallback_reason = _run_optimizer_fallback(attempt)
    else:
        fit_result = attempt(method_name)

    if fit_result is None:
        if attempts is None:
            raise RuntimeError("MURAL spectral fitting returned no result")
        # Persist both errors even when there is no fit to return.
        _save_spectral_fit_config(
            session, analysis_mode, model_name, statistic_name, None, {},
            src_range, detectors, None, None, None, None, None,
            optimizer_attempts=attempts, selection_reason=reason,
            fallback_reason=fallback_reason,
        )
        raise RuntimeError("Both spectral optimizers failed: " + "; ".join(
            f"{name}: {info['error']}" for name, info in attempts.items()
        ))

    fit_result.optimizer_attempts = attempts
    fit_result.selection_reason = reason
    fit_result.fallback_reason = fallback_reason
    selected_method = fit_result.method_name
    _, selected_options = _get_fit_method(selected_method)
    # Preserve the historical canonical filename for the selected solution.
    # Method-specific files remain available for direct comparison.
    plot_path = fit_result.plot_path
    if plot_path is not None:
        canonical = plot_path.with_name(
            plot_path.stem.removesuffix("_" + selected_method) + plot_path.suffix
        )
        if canonical != plot_path:
            try:
                shutil.copy2(plot_path, canonical)
            except OSError as exc:
                print(f"Warning: could not restore chosen-method plot: {exc}")

    if save_fitters:
        fit_result.fitter_archive = _save_native_fitters(
            session, fit_result, completed_fits, fitter_class, phas, bkgds,
            rsps, selected_specs, energy_range,
        )

    _save_spectral_fit_config(
        session, analysis_mode, model_name, statistic_name, selected_method,
        selected_options, src_range, detectors, fit_result.fitter,
        fit_result.parameters, fit_result.fluence, fit_result.gof, plot_path,
        quality_flags=fit_result.quality_flags,
        optimizer_success=fit_result.optimizer_success,
        optimizer_message=fit_result.optimizer_message,
        optimizer_attempts=attempts, selection_reason=reason,
        fallback_reason=fallback_reason,
        fitter_archive=fit_result.fitter_archive,
    )
    return fit_result


def _save_native_fitters(session, selected, completed, fitter_class,
                         phas, bkgds, rsps, specs, energy_range):
    """Save GDT fitters and immutable fit-specific provenance, never refit.

    GDT's native load() uses pickle. Archives must only be loaded from trusted
    sources, with the original GDT version. The unfitted recovery archive is
    for a completed, explicitly nonconverged TNC without a completed NM fit.
    """
    from . import __version__ as mural_version

    prep = session["prep"]
    bb = session["bb_result"]
    background = session["bkgd_fit"]
    root = burst_output_dir_from_data_dir(prep.config.burst_dir).resolve()
    folder = root / "spectral_fitters" / selected.statistic_name / selected.model_name / uuid4().hex
    folder.mkdir(parents=True, exist_ok=False)

    def save(fitter, filename):
        path = folder / filename
        fitter.save(str(path))  # Native GDT serialization.
        return {"path": str(path), "sha256": sha256(path.read_bytes()).hexdigest()}

    try:
        archive = {
            "schema_version": 1,
            "gdt_version": version("astro-gdt"),
            "mural_version": mural_version,
            "manifest": str(folder / "manifest.yaml"),
            "burst_dir": str(Path(prep.config.burst_dir).resolve()),
            "event_t0": float(prep.event_t0),
            "source_window": [float(prep.config.src_t0), float(prep.config.src_t1)],
            "background_window": [float(prep.config.bkg_t0), float(prep.config.bkg_t1)],
            "source_interval": [float(v) for v in selected.src_range],
            "fluence_energy_range": [float(v) for v in energy_range],
            "bayesian_blocks": {
                "edges": [float(v) for v in bb.edges],
                "p0": float(bb.p0), "dt": float(bb.dt),
                "duration_edges": ([float(v) for v in bb.duration_edges]
                                   if bb.duration_edges is not None else None),
            },
            "background_fit_settings": getattr(background, "fit_settings", None),
            "background_groups": {
                group: {"best_order": int(summary.best_order),
                        "tested_orders": [int(v) for v in summary.tested_orders]}
                for group, summary in background.groups.items()
            },
            "detector_products": [
                {"name": spec.name, "tte_path": str(spec.tte_path),
                 "response_path": (str(spec.response_path)
                                   if spec.response_path is not None else None),
                 "energy_range": [float(v) for v in spec.energy_range],
                 "channel_mask": np.asarray(pha.channel_mask, dtype=bool).tolist(),
                 "exposure": float(pha.exposure)}
                for spec, pha in zip(specs, phas)
            ],
            "completed": {},
            "recovery": None,
        }
        for name, result in completed.items():
            record = save(result.fitter, f"{name}_completed.npz")
            record.update({"fit_statistic": float(result.fitter.statistic),
                           "dof": int(result.fitter.dof),
                           "optimizer_success": result.optimizer_success})
            if result.plot_path is not None:
                plot = folder / f"{name}.png"
                shutil.copy2(result.plot_path, plot)
                record["plot"] = str(plot)
            archive["completed"][name] = record
        tnc = completed.get("TNC")
        if (tnc is not None and tnc.optimizer_success is False
                and "Nelder-Mead" not in completed):
            name, options = _get_fit_method("Nelder-Mead")
            recovery = fitter_class(phas, bkgds, rsps, method=name)
            archive["recovery"] = {
                **save(recovery, "Nelder-Mead_unfitted.npz"),
                "method": name, "fit_options": options, "status": "unfitted",
            }
    except Exception:
        # Never leave an incomplete archive looking usable. This directory
        # was created exclusively by this call and has a unique identifier.
        shutil.rmtree(folder)
        raise
    print(f"Saved native GDT fitter archives: {folder}")
    return archive


def _fit_prepared_model(
    session, analysis_mode, model_name, statistic_name, method_name, fit_options,
    src_range, detectors, fitter_class, spectral_model, phas, bkgds, rsps,
    selected_specs, energy_range,
):
    """Fit a fresh model/fitter using already prepared detector products."""
    burst_dir = Path(session["prep"].config.burst_dir)
    fitter = fitter_class(
        phas,
        bkgds,
        rsps,
        method=method_name,
    )

    fitter.fit(
        spectral_model,
        options=fit_options,
    )

    # Read the actual optimizer result, not the presence of finite parameters.
    # GDT's success flag is a numerical convergence assessment, not a GOF test.
    optimizer_success, optimizer_message = _get_optimizer_convergence(fitter)
    convergence_text = (
        "unknown" if optimizer_success is None
        else "yes" if optimizer_success else "no"
    )
    print(f"Optimizer converged: {convergence_text}")
    print(f"Optimizer message: {optimizer_message or '(none supplied)'}")
    print(f"Fit statistic: {fitter.statistic}")
    print(f"Degrees of freedom: {fitter.dof}")

    plot_path = _plot_time_integrated_fit(
        session,
        fitter,
        src_range,
        model_name,
        statistic_name,
        method_name=method_name,
    )

    parameters = _print_fit_parameters(
        fitter,
        spectral_model,
        confidence_level=0.9,
    )

    fluence = _print_fluence(
        fitter,
        src_range,
        energy_range=energy_range,
        confidence_level=0.9,
    )

    fit_energy_min = min(float(spec.energy_range[0]) for spec in selected_specs)
    fit_energy_max = max(float(spec.energy_range[1]) for spec in selected_specs)
    quality_flags = _spectral_fit_quality_flags(
        parameters, fluence, fit_energy_max=fit_energy_max,
        fit_energy_min=fit_energy_min, spectral_model=spectral_model,
    )
    if optimizer_success is False:
        quality_flags.append("optimizer_not_converged")
    _print_spectral_quality_warning(quality_flags, method_name)

    fit_result = SpectralFitResult(
        mode=analysis_mode,
        model_name=model_name,
        statistic_name=statistic_name,
        src_range=src_range,
        detectors=detectors,
        fitter=fitter,
        model=spectral_model,
        parameters=parameters,
        fluence=fluence,
        method_name=method_name,
        quality_flags=quality_flags,
        optimizer_success=optimizer_success,
        optimizer_message=optimizer_message,
        plot_path=plot_path,
    )

    if statistic_name in {
        "pstat",
        "pgstat",
    }:
        # Local import avoids a module-level circular import because
        # spectral_gof imports spectral_fitting for shared model/fitter helpers.
        from . import spectral_gof

        gof_result = spectral_gof.run(
            session,
            burst_dir,
            fit_result,
            model_name,
            method="auto",
        )

        fit_result.gof = gof_result

        spectral_gof.print_summary(
            gof_result
        )

    else:
        print(
            "\nSpectral goodness of fit"
        )
        print(
            f"Automatic GOF is not currently "
            f"supported for {statistic_name}."
        )

    return fit_result


def _finite_fit_statistic(fit):
    try:
        value = float(fit.fitter.statistic)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    return value if np.isfinite(value) else None


def _run_optimizer_fallback(attempt):
    """Try TNC, then Nelder-Mead if TNC fails or is not converged.

    Args:
        attempt (callable): Function taking an optimizer name and returning
            an individual spectral-fit result.

    Returns:
        (tuple): Selected fit (or None if both attempts fail), per-optimizer
            diagnostics, selection reason, and fallback reason.

    Note:
        Prefer the smaller finite P-stat regardless of convergence. If the
        statistics tie or both are nonfinite, prefer a converged NM over a
        nonconverged or unknown TNC; otherwise retain TNC. Retain the sole
        completed fit if only one attempt succeeds. No GOF screening is
        applied by this selection policy.
    """
    fits, attempts = {}, {}
    fallback_reason = None
    for name in ("TNC", "Nelder-Mead"):
        if name == "Nelder-Mead":
            tnc = attempts["TNC"]
            if tnc["status"] == "completed" and tnc["optimizer_success"] is True:
                break
            fallback_reason = (
                "tnc_exception" if tnc["status"] == "error"
                else "tnc_optimizer_not_converged_or_unknown"
            )
        print(f"Optimizer attempt: {name}")
        try:
            fit = attempt(name)
            if fit is None:
                raise RuntimeError("MURAL spectral fitting returned no result")
            info = {
                "status": "completed",
                "optimizer_success": fit.optimizer_success,
                "optimizer_message": fit.optimizer_message,
                "fit_statistic": _finite_fit_statistic(fit),
                "raw_fit_statistic": float(fit.fitter.statistic),
                "dof": int(fit.fitter.dof),
                "parameters": fit.parameters,
                "fluence": _fluence_to_yaml(fit.fluence),
                "quality_flags": list(fit.quality_flags or []),
                "goodness_of_fit": _gof_to_yaml(fit.gof),
                "plot": str(fit.plot_path) if fit.plot_path is not None else None,
                "error": None,
            }
            fits[name] = fit
            attempts[name] = info
        except Exception as exc:
            attempts[name] = {
                "status": "error", "optimizer_success": None,
                "optimizer_message": None, "fit_statistic": None,
                "raw_fit_statistic": None, "dof": None, "parameters": None, "fluence": None,
                "quality_flags": [], "goodness_of_fit": None, "plot": None,
                "error": f"{type(exc).__name__}: {exc}",
            }
            print(f"{name} failed: {exc}")

    if not fits:
        return None, attempts, "both_methods_error", fallback_reason
    if len(fits) == 1:
        selected = next(iter(fits))
        reason = "only_available_fit"
    else:
        tnc, nm = attempts["TNC"], attempts["Nelder-Mead"]
        a, b = tnc["fit_statistic"], nm["fit_statistic"]
        nm_converged = nm["optimizer_success"] is True and tnc["optimizer_success"] is not True
        if a is not None and b is not None:
            if b < a:
                selected, reason = "Nelder-Mead", "nelder_mead_lower_pstat"
            elif a < b:
                selected, reason = "TNC", "tnc_lower_pstat"
            elif nm_converged:
                selected, reason = "Nelder-Mead", "equal_pstat_nelder_mead_converged"
            else:
                selected, reason = "TNC", "equal_pstat_keep_tnc"
        elif b is not None:
            selected, reason = "Nelder-Mead", "only_nelder_mead_finite_pstat"
        elif a is not None:
            selected, reason = "TNC", "only_tnc_finite_pstat"
        elif nm_converged:
            selected, reason = "Nelder-Mead", "neither_stat_finite_nelder_mead_converged"
        else:
            selected, reason = "TNC", "neither_stat_finite_keep_tnc"
    print(f"Selected optimizer: {selected} ({reason})")
    return fits[selected], attempts, reason, fallback_reason


def _fit_best_model_for_src_range(
    session,
    src_range: Tuple[float, float],
    statistic: str,
    method: str = "TNC",
) -> SpectralFitResult:

    """Select the preferred spectral model for one source interval.

    Args:
        session (dict): Shared analysis state.
        src_range (tuple): Source time interval in seconds.
        statistic (str): Fit statistic used for all candidate models.

    Returns:
        SpectralFitResult: Preferred fit among the power-law, Comptonized,
            and Band models.
    """

    powerlaw_result = _fit_time_integrated_single_model(
        session,
        model="powerlaw",
        statistic=statistic,
        src_range=src_range,
        method=method,
    )

    comptonized_result = _fit_time_integrated_single_model(
        session,
        model="comptonized",
        statistic=statistic,
        src_range=src_range,
        method=method,
    )

    band_result = _fit_time_integrated_single_model(
        session,
        model="band",
        statistic=statistic,
        src_range=src_range,
        method=method,
    )

    delta_pl_comp = powerlaw_result.fitter.statistic - comptonized_result.fitter.statistic
    delta_comp_band = comptonized_result.fitter.statistic - band_result.fitter.statistic

    print("\nBest-fit model comparison")
    print(f"Interval: ({src_range[0]:.6f}, {src_range[1]:.6f})")
    print(
        f"Power-law:   statistic = {powerlaw_result.fitter.statistic:.6f}, "
        f"dof = {powerlaw_result.fitter.dof}"
    )
    print(
        f"Comptonized: statistic = {comptonized_result.fitter.statistic:.6f}, "
        f"dof = {comptonized_result.fitter.dof}"
    )
    print(
        f"Band:        statistic = {band_result.fitter.statistic:.6f}, "
        f"dof = {band_result.fitter.dof}"
    )

    print(f"Δstat (PL -> Comp):   {delta_pl_comp:.6f}")
    print(f"Δstat (Comp -> Band): {delta_comp_band:.6f}")

    selected_result = powerlaw_result

    # Increase model complexity only when the improvement in fit statistic exceeds
    # the fixed pipeline threshold for the corresponding nested-model comparison.
    if delta_pl_comp > 8.58:
        selected_result = comptonized_result

        if delta_comp_band > 11.83:
            selected_result = band_result

    print(f"Selected best-fit model: {selected_result.model_name}")

    best_gof_result = _print_gof_comparison(
        [
            powerlaw_result,
            comptonized_result,
            band_result,
        ]
    )

    _save_best_fit_comparison_config(
        session,
        "time_resolved",
        src_range,
        statistic,
        powerlaw_result,
        comptonized_result,
        band_result,
        selected_result,
        best_gof_result,
        delta_pl_comp,
        delta_comp_band,
    )

    return selected_result


def _run_time_integrated(
    session,
    model: str = "comptonized",
    statistic: str = "pstat",
    method: str = "TNC",
    fluence_energy_range=None,
    optimizer_fallback=False,
    save_fitters=False,
) -> SpectralFitResult:

    """Run a time-integrated spectral analysis.

    Args:
        session (dict): Shared analysis state containing preprocessing,
            Bayesian-Blocks, and background-fit results.
        model (str): Spectral model to fit, or ``"best_fit"`` to compare
            supported candidate models.
        statistic (str): Fit statistic to use.

    Returns:
        SpectralFitResult: Completed time-integrated spectral-fit result.

    Raises:
        ValueError: If required session products are missing.
    """

    prep = session["prep"]
    bb_result = session["bb_result"]
    bkgd_result = session["bkgd_fit"]

    if prep is None:
        raise ValueError("session['prep'] is required for spectral fitting.")
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for spectral fitting.")
    if bkgd_result is None:
        raise ValueError("session['bkgd_fit'] is required for spectral fitting.")

    if model.lower() == "best_fit":
        return _fit_time_integrated_best_model(
            session,
            statistic=statistic,
            method=method,
            fluence_energy_range=fluence_energy_range,
            optimizer_fallback=optimizer_fallback,
            save_fitters=save_fitters,
        )

    return _fit_time_integrated_single_model(
        session,
        model=model,
        statistic=statistic,
        method=method,
        fluence_energy_range=fluence_energy_range,
        optimizer_fallback=optimizer_fallback,
        save_fitters=save_fitters,
    )


def _fit_time_integrated_best_model(
    session,
    statistic: str,
    method: str = "TNC",
    fluence_energy_range=None,
    optimizer_fallback=False,
    save_fitters=False,
) -> SpectralFitResult:

    """Select the preferred model for the integrated source interval.

    Args:
        session (dict): Shared analysis state.
        statistic (str): Fit statistic used for all candidate models.

    Returns:
        SpectralFitResult: Preferred time-integrated fit among the power-law,
            Comptonized, and Band models.
    """

    powerlaw_result = _fit_time_integrated_single_model(
        session,
        model="powerlaw",
        statistic=statistic,
        method=method,
        fluence_energy_range=fluence_energy_range,
        optimizer_fallback=optimizer_fallback,
        save_fitters=save_fitters,
    )

    comptonized_result = _fit_time_integrated_single_model(
        session,
        model="comptonized",
        statistic=statistic,
        method=method,
        fluence_energy_range=fluence_energy_range,
        optimizer_fallback=optimizer_fallback,
        save_fitters=save_fitters,
    )

    band_result = _fit_time_integrated_single_model(
        session,
        model="band",
        statistic=statistic,
        method=method,
        fluence_energy_range=fluence_energy_range,
        optimizer_fallback=optimizer_fallback,
        save_fitters=save_fitters,
    )

    delta_pl_comp = powerlaw_result.fitter.statistic - comptonized_result.fitter.statistic
    delta_comp_band = comptonized_result.fitter.statistic - band_result.fitter.statistic

    print("\nBest-fit model comparison")
    print(
        f"Power-law:   statistic = {powerlaw_result.fitter.statistic:.6f}, "
        f"dof = {powerlaw_result.fitter.dof}"
    )
    print(
        f"Comptonized: statistic = {comptonized_result.fitter.statistic:.6f}, "
        f"dof = {comptonized_result.fitter.dof}"
    )
    print(
        f"Band:        statistic = {band_result.fitter.statistic:.6f}, "
        f"dof = {band_result.fitter.dof}"
    )

    print(f"Δstat (PL -> Comp):   {delta_pl_comp:.6f}")
    print(f"Δstat (Comp -> Band): {delta_comp_band:.6f}")

    selected_result = powerlaw_result

    # Increase model complexity only when the improvement in fit statistic exceeds
    # the fixed pipeline threshold for the corresponding nested-model comparison.
    if delta_pl_comp > 8.58:
        selected_result = comptonized_result

        if delta_comp_band > 11.83:
            selected_result = band_result

    print(f"Selected best-fit model: {selected_result.model_name}")

    best_gof_result = _print_gof_comparison(
        [
            powerlaw_result,
            comptonized_result,
            band_result,
        ]
    )

    _save_best_fit_comparison_config(
        session,
        "time_integrated",
        selected_result.src_range,
        statistic,
        powerlaw_result,
        comptonized_result,
        band_result,
        selected_result,
        best_gof_result,
        delta_pl_comp,
        delta_comp_band,
    )

    return selected_result


def _run_time_resolved(
    session,
    model: str = "comptonized",
    statistic: str = "pstat",
    method: str = "TNC",
    interval_mode: str = "bb_intervals",
    interval_input=None,
) -> SpectralFitResult:

    """Run spectral fits over a sequence of source intervals.

    Args:
        session (dict): Shared analysis state containing preprocessing,
            Bayesian-Blocks, and background-fit results.
        model (str): Spectral model to fit, or ``"best_fit"`` to compare
            supported candidate models in each interval.
        statistic (str): Fit statistic to use.
        interval_mode (str): Interval definition mode, either
            ``"bb_intervals"`` or ``"user_intervals"``.
        interval_input (dict, optional): User-defined interval settings when
            ``interval_mode`` is ``"user_intervals"``.

    Returns:
        SpectralFitResult: Container holding the individual time-resolved
            spectral-fit results.

    Raises:
        ValueError: If required session products are missing or interval
            settings are invalid.
    """

    prep = session["prep"]
    bb_result = session["bb_result"]
    bkgd_result = session["bkgd_fit"]

    if prep is None:
        raise ValueError("session['prep'] is required for spectral fitting.")
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for spectral fitting.")
    if bkgd_result is None:
        raise ValueError("session['bkgd_fit'] is required for spectral fitting.")

    intervals = _build_time_resolved_intervals(
        session,
        interval_mode=interval_mode,
        interval_input=interval_input,
    )

    print("Time-resolved spectral analysis")
    print(f"Model:         {model}")
    print(f"Statistic:     {statistic}")
    print(f"Interval mode: {interval_mode}")
    print("Intervals:")
    for src_range in intervals:
        print(f"  ({src_range[0]:.6f}, {src_range[1]:.6f})")

    resolved_results = []

    for src_range in intervals:
        print(f"\nFitting interval ({src_range[0]:.6f}, {src_range[1]:.6f})")

        if model.lower() == "best_fit":
            result = _fit_best_model_for_src_range(
                session,
                src_range=src_range,
                statistic=statistic,
                method=method,
            )
        else:
            result = _fit_time_integrated_single_model(
                session,
                model=model,
                statistic=statistic,
                src_range=src_range,
                method=method,
            )

        resolved_results.append(result)

    detectors = resolved_results[0].detectors if len(resolved_results) > 0 else []

    return SpectralFitResult(
        mode="time_resolved",
        model_name=model,
        statistic_name=statistic,
        src_range=None,
        detectors=detectors,
        fitter=None,
        model=None,
        resolved_results=resolved_results,
    )


def run(
    session,
    mode: str = "time_integrated",
    model: str = "comptonized",
    statistic: str = "pstat",
    method: str = "TNC",
    interval_mode: str = None,
    interval_input=None,
    fluence_energy_range=None,
    optimizer_fallback=False,
    save_fitters=False,
) -> SpectralFitResult:

    """Run time-integrated or time-resolved spectral fitting with GDT.

    Args:
        session (dict): Analysis state containing preprocessing, Bayesian-Block,
            and background-fit products.
        mode (str, optional): ``"time_integrated"`` (default) or ``"time_resolved"``.
        model (str, optional): ``"powerlaw"``, ``"comptonized"`` (default),
            ``"band"``, ``"blackbody"``, ``"double_blackbody"``, or ``"best_fit"``
            to compare power-law, Comptonized, and Band models.
        statistic (str, optional): ``"cstat"``, ``"pstat"`` (default), or
            ``"pgstat"``.
        method (str, optional): Optimizer name: TNC (default), Nelder-Mead,
            or SLSQP.
        interval_mode (str, optional): ``"bb_intervals"`` or ``"user_intervals"``
            for time-resolved fitting. Default is None; specify the interval
            mode for time-resolved analysis.
        interval_input (dict, optional): User-defined time-resolved interval
            settings. Default is None.
        fluence_energy_range ((float, float), optional): Fluence integration
            bounds in keV for time-integrated fits. Default is None (derive
            the bounds from the configured NaI/BGO energy limits).
        optimizer_fallback (bool, optional): If True, retry a failed or
            nonconverged TNC attempt with Nelder-Mead. Default is False.
        save_fitters (bool, optional): If True, save native GDT fitter archives
            and associated provenance. Default is False.

    Returns:
        (:class:`~mural.spectral_fitting.SpectralFitResult`): Spectral fit
            products or a collection of time-resolved fit results.

    Raises:
        ValueError: If the requested mode, model, statistic, or option
            combination is unsupported.

    Note:
        Fallback and fitter persistence are supported only for time-integrated
        P-stat fits with TNC. Fallback uses independently initialized models
        and the same detector products. A converged TNC fit is not retried.
        Otherwise the preferred completed fit is selected by finite P-stat,
        with convergence used to break ties. Convergence does not establish
        goodness of fit.

        Persistence uses :meth:`~gdt.core.spectra.fitting.SpectralFitter.save`
        for completed fits. An unfitted Nelder-Mead archive is also saved for
        an explicitly nonconverged TNC fit with no completed NM attempt.
        Load only trusted archives with compatible GDT software because GDT
        deserialization uses pickle. Automated independent recovery is not
        part of this API.
    """

    mode = mode.lower()
    if optimizer_fallback and (mode != "time_integrated" or
                               statistic.lower() != "pstat" or
                               _get_fit_method(method)[0] != "TNC"):
        raise ValueError("optimizer_fallback requires time_integrated P-stat with TNC")

    if save_fitters and (mode != "time_integrated" or
                         statistic.lower() != "pstat" or
                         _get_fit_method(method)[0] != "TNC"):
        raise ValueError("save_fitters requires time_integrated P-stat with TNC")

    if mode == "time_integrated":
        return _run_time_integrated(
            session,
            model=model,
            statistic=statistic,
            method=method,
            fluence_energy_range=fluence_energy_range,
            optimizer_fallback=optimizer_fallback,
            save_fitters=save_fitters,
        )

    elif mode == "time_resolved":
        if fluence_energy_range is not None:
            raise ValueError(
                "fluence_energy_range is currently supported for time_integrated mode only"
            )
        return _run_time_resolved(
            session,
            model=model,
            statistic=statistic,
            method=method,
            interval_mode=interval_mode,
            interval_input=interval_input,
        )

    else:
        raise ValueError(
            "mode must be one of: 'time_integrated', 'time_resolved'"
        )
