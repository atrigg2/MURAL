"""Perform time-integrated and time-resolved spectral fitting for GBM data.

This module prepares detector-specific source spectra, response matrices, and
background models for spectral fitting with GDT. It supports power-law,
Comptonized, and Band models with C-stat, P-stat, or PG-stat likelihoods, and
can select a preferred model from fit-statistic improvements.

Spectral fit parameters, fluence estimates, model comparisons, and diagnostic
plots are saved alongside the burst dataset for later analysis.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple
import re

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from gdt.missions.fermi.gbm.tte import GbmTte
from gdt.missions.fermi.gbm.collection import GbmDetectorCollection
from gdt.missions.fermi.gbm.response import GbmRsp, GbmRsp2

from gdt.core.plot.model import ModelFit
from gdt.core.background.fitter import BackgroundFitter
from gdt.core.background.binned import Polynomial
from gdt.core.binning.unbinned import bin_by_time
from gdt.core.spectra.fitting import (
    SpectralFitter, 
    SpectralFitterCstat,
    SpectralFitterPgstat,
)
from gdt.core.spectra.functions import PowerLaw, Comptonized, Band


try:
    from modules.config_loader import (
        load_burst_defaults,
        load_burst_spectral_config,
        save_burst_spectral_config,
        burst_spectral_config_path,
    )
except ImportError:
    from config_loader import (
        load_burst_defaults,
        load_burst_spectral_config,
        save_burst_spectral_config,
        burst_spectral_config_path,
    )


@dataclass
class SpectralFitResult:

    """Store the products from a spectral-fitting analysis.

    Attributes:
        mode (str): Analysis mode, such as ``"time_integrated"`` or
            ``"time_resolved"``.
        model_name (str): Spectral model used for the fit.
        statistic_name (str): Fit statistic used by the spectral fitter.
        src_range: Source time interval in seconds for an individual fit.
        detectors: Detector identifiers included in the fit.
        fitter: GDT spectral fitter for an individual fit.
        model: GDT spectral model associated with the fit.
        resolved_results: Individual fit results for time-resolved analysis.
        parameters: Best-fit parameter values and uncertainties.
        fluence: Photon- and energy-fluence estimates and uncertainties.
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


class SpectralFitterPstat(SpectralFitter):

    """Fit Poisson source counts with a known background model."""

    def __init__(self, pha_list, bkgd_list, rsp_list, **kwargs):

        """Initialize a spectral fitter using the custom P-stat likelihood.

        Args:
            pha_list: Source PHA spectra for the fitted detector set.
            bkgd_list: Background spectra corresponding to the source data.
            rsp_list: Detector response matrices for the fitted spectra.
            **kwargs: Additional arguments passed to ``SpectralFitter``.
        """

        super().__init__(pha_list, bkgd_list, rsp_list, pstat, **kwargs)

    def _eval_stat(self, set_num, src_model):

        """Evaluate the P-stat likelihood for one fitted dataset.

        Args:
            set_num (int): Index of the detector dataset to evaluate.
            src_model: Predicted source-model rates for the dataset.

        Returns:
            float: P-stat likelihood value for the selected dataset.
        """

        return self._stat(
            self._data[set_num],
            src_model,
            self._exposure[set_num],
            self._back_rates[set_num],
        )


def pstat(obs_counts, mod_rates, exposure, back_rates):

    """Evaluate the Poisson likelihood for source plus known background.

    Args:
        obs_counts: Observed counts in each spectral bin.
        mod_rates: Predicted source-model count rates.
        exposure: Exposure for the fitted dataset.
        back_rates: Known background count rates.

    Returns:
        float: Summed log-likelihood value over valid spectral bins.
    """

    mask = (obs_counts > 0) & ((mod_rates + back_rates) > 0.0)
    stat = np.zeros_like(obs_counts, dtype=float)

    stat[mask] = (
        exposure * (mod_rates[mask] + back_rates[mask])
        - obs_counts[mask] * np.log(exposure * (mod_rates[mask] + back_rates[mask]))
        - obs_counts[mask] * (1.0 - np.log(obs_counts[mask]))
    )

    mask = (obs_counts == 0) & ((mod_rates + back_rates) > 0.0)
    stat[mask] = exposure * (mod_rates[mask] + back_rates[mask])

    return -stat.sum()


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

    else:
        raise ValueError(
            "model must be one of: 'powerlaw', 'comptonized', 'band', 'best_fit'"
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


def _find_tte_and_rsp2_files(burst_dir: Path):

    """Match detector TTE files with their response files.

    Args:
        burst_dir (pathlib.Path): Directory containing GBM burst data products.

    Returns:
        tuple: Sorted detector names, detector-to-TTE mapping, and
            detector-to-response mapping.
    """

    files = sorted(burst_dir.glob("*"))
    tte_map = {}
    rsp2_map = {}

    det_re = re.compile(r"_(n[0-9]|na|nb|b0|b1)_", re.IGNORECASE)

    for f in files:
        m = det_re.search(f.name)
        if not m:
            continue

        det = m.group(1).lower()
        name = f.name.lower()

        if "_tte_" in name:
            tte_map[det] = f
        elif name.endswith(".rsp2") or name.endswith(".rsp"):
            rsp2_map[det] = f

    # Retain only detectors that have both event data and a matching response,
    # since both products are required for spectral fitting.
    common = sorted(set(tte_map) & set(rsp2_map))

    return common, tte_map, rsp2_map


def _load_background_orders(cfg):

    """Load the selected background polynomial orders from burst defaults.

    Args:
        cfg: Preprocessing configuration containing the burst-data directory.

    Returns:
        tuple: Selected NaI and BGO polynomial orders. The BGO order may be
            ``None`` when no BGO background fit was saved.

    Raises:
        RuntimeError: If the saved NaI background polynomial order is missing.
    """

    defaults = load_burst_defaults(cfg.burst_dir)

    if not isinstance(defaults, dict):
        raise RuntimeError(
            "Burst defaults are unavailable; cannot determine the "
            "background polynomial order for spectral fitting."
        )

    background_fit = defaults.get("background_fit")

    if not isinstance(background_fit, dict):
        raise RuntimeError(
            "Burst defaults do not contain background-fit results."
        )

    nai_fit = background_fit.get("nai")
    bgo_fit = background_fit.get("bgo")

    if not isinstance(nai_fit, dict) or nai_fit.get("best_order") is None:
        raise RuntimeError(
            "Saved NaI background polynomial order is unavailable."
        )

    nai_order = int(nai_fit["best_order"])

    bgo_order = None
    if isinstance(bgo_fit, dict) and bgo_fit.get("best_order") is not None:
        bgo_order = int(bgo_fit["best_order"])

    return nai_order, bgo_order


def _background_fit_ranges_from_bb(phaii, bb_result):

    """Build the background-fit intervals used by the background-analysis stage.

    Args:
        phaii: Detector PHAII providing the available time-bin boundaries.
        bb_result: Bayesian-Blocks result defining the detected burst interval.

    Returns:
        list[tuple]: Pre- and post-burst background fitting intervals in seconds.

    Raises:
        ValueError: If too few Bayesian-Block edges are available.
    """

    edges = np.asarray(bb_result.edges, dtype=float)

    if len(edges) < 3:
        raise ValueError(
            "Bayesian Blocks must provide at least 3 edges to define "
            "background-fit intervals."
        )

    src_start = float(edges[1]) - 0.5
    src_stop = float(edges[-2]) + 0.5

    t0 = float(phaii.data.tstart[0])
    t1 = float(phaii.data.tstop[-1])

    return [(t0, src_start), (src_stop, t1)]


def _load_detector_collections(burst_dir: Path, use_bgo: bool = True):

    """Load matched TTE and response files into detector collections.

    Args:
        burst_dir (pathlib.Path): Directory containing GBM burst data products.
        use_bgo (bool): Whether BGO detectors may be included.

    Returns:
        tuple: Detector names, TTE detector collection, and response
            detector collection.

    Raises:
        RuntimeError: If no matched detector pairs are found or an unsupported
            response-file type is encountered.
    """

    detectors, tte_map, rsp2_map = _find_tte_and_rsp2_files(burst_dir)

    if not use_bgo:
        detectors = [
            det
            for det in detectors
            if det not in ("b0", "b1")
        ]
        print("BGO data disabled; excluding BGO detector files from spectral fitting.")

    if not detectors:
        raise RuntimeError(
            f"No matched TTE/response detector pairs found in {burst_dir}"
        )

    tte_objs = [
        GbmTte.open(str(tte_map[det]))
        for det in detectors
    ]

    rsp2_objs = []

    for det in detectors:
        rsp_path = rsp2_map[det]
        name = rsp_path.name.lower()

        if name.endswith(".rsp2"):
            rsp2_objs.append(GbmRsp2.open(str(rsp_path)))
        elif name.endswith(".rsp"):
            rsp2_objs.append(GbmRsp.open(str(rsp_path)))
        else:
            raise RuntimeError(f"Unsupported response file type: {rsp_path}")

    tte_files = GbmDetectorCollection.from_list(
        tte_objs,
        names=detectors,
    )
    rsp_files = GbmDetectorCollection.from_list(
        rsp2_objs,
        names=detectors,
    )

    return detectors, tte_files, rsp_files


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


def _plot_time_integrated_fit(session, fitter, src_range, model_name, statistic_name):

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
    burst_root = Path(cfg.burst_dir).expanduser().resolve().parent
    outdir = (
        burst_root
        / "spectral_fit_plots"
        / statistic_name
        / model_name
    )
    outdir.mkdir(parents=True, exist_ok=True)

    outfile = outdir / f"{burst_name}_{model_name}_{statistic_name}_({src_range[0]:.6f}_{src_range[1]:.6f}).png"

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


def _save_spectral_fit_config(
    session,
    analysis_mode,
    model_name,
    statistic_name,
    src_range,
    detectors,
    fitter,
    parameters,
    fluence,
    plot_path,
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
        "method": "TNC",
        "maxfun": 10000,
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
        "fit_statistic": float(fitter.statistic),
        "dof": int(fitter.dof),
        "parameters": parameters,
        "fluence": _fluence_to_yaml(fluence),
        "plot": str(plot_path) if plot_path is not None else None,
    }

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
                "fit_statistic": float(powerlaw_result.fitter.statistic),
                "dof": int(powerlaw_result.fitter.dof),
            },
            "comptonized": {
                "fit_statistic": float(comptonized_result.fitter.statistic),
                "dof": int(comptonized_result.fitter.dof),
            },
            "band": {
                "fit_statistic": float(band_result.fitter.statistic),
                "dof": int(band_result.fitter.dof),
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
    }

    spectral_config[analysis_mode]["best_fit_comparisons"].append(comparison_record)

    save_burst_spectral_config(burst_dir, spectral_config)
    print(f"Saved best-fit comparison: {burst_spectral_config_path(burst_dir)}")


def _fit_time_integrated_single_model(
    session,
    model: str,
    statistic: str,
    src_range: Tuple[float, float] = None,
) -> SpectralFitResult:

    """Fit one spectral model over a single source interval.

    Args:
        session (dict): Shared analysis state containing preprocessing and
            Bayesian-Blocks results.
        model (str): Spectral model to fit.
        statistic (str): Fit statistic to use.
        src_range (tuple, optional): Explicit source interval in seconds. If
            omitted, the integrated Bayesian-Block interval is used.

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

    analysis_mode = "time_resolved" if src_range is not None else "time_integrated"

    if src_range is None:
        src_range = _time_integrated_interval_from_bb(session)
    detectors, tte_files, rsp_files = _load_detector_collections(
        burst_dir,
        use_bgo=cfg.use_bgo,
    )

    print("Time-integrated spectral analysis")
    print(f"Model:     {model_name}")
    print(f"Statistic: {statistic_name}")
    print("Method:    TNC")
    print(f"Interval:  ({src_range[0]:.6f}, {src_range[1]:.6f})")
    print(f"Detectors: {', '.join(detectors)}")

    # --- Detector-specific PHAIIs for background fitting ---
    phaiis = []
    rsps = []

    for tte_file, rsp_file in zip(tte_files, rsp_files):
        tte_ts = tte_file.slice_time([cfg.bkg_t0, cfg.bkg_t1])
        tte_phaii = tte_ts.to_phaii(bin_by_time, bb_result.dt, time_ref=0.0)
        phaiis.append(tte_phaii)

        # RSP2 files contain time-dependent responses, so extract the DRM at the
        # analysis reference time; single-response RSP files can be used directly.
        if hasattr(rsp_file, "extract_drm"):
            rsps.append(rsp_file.extract_drm(atime=0.0))
        else:
            rsps.append(rsp_file)

    files = GbmDetectorCollection.from_list(phaiis, names=detectors)
    rsps = GbmDetectorCollection.from_list(rsps, names=detectors)

    # Refit each detector background using the same Bayesian-Block-defined source
    # exclusion and polynomial order selected by the background-fit stage.
    nai_bkgd_order, bgo_bkgd_order = _load_background_orders(cfg)

    backfitters = [
        BackgroundFitter.from_phaii(
            file,
            Polynomial,
            time_ranges=_background_fit_ranges_from_bb(file, bb_result),
        )
        for file in files
    ]

    for detector, backfitter in zip(detectors, backfitters):
        if detector.lower().startswith("b"):
            if bgo_bkgd_order is None:
                raise RuntimeError(
                    "Saved BGO background polynomial order is unavailable."
                )
            order = bgo_bkgd_order
        else:
            order = nai_bkgd_order

        backfitter.fit(order=order)

    backfitters = GbmDetectorCollection.from_list(
        backfitters,
        dets=files.detector(),
    )

    # Interpolate every fitted detector background onto the common PHAII time-bin
    # grid before extracting the background spectra used by the spectral fitter.
    bkgds = backfitters.interpolate_bins(files.data()[0].tstart, files.data()[0].tstop)
    bkgds = GbmDetectorCollection.from_list(bkgds, dets=files.detector())

    # Apply the configured NaI and BGO energy selections separately when
    # constructing the detector source spectra used by the joint fit.
    phas = files.to_pha(
        time_ranges=src_range,
        nai_kwargs={'energy_range': (cfg.nai_emin, cfg.nai_emax)},
        bgo_kwargs={'energy_range': (cfg.bgo_emin, cfg.bgo_emax)},
    )

    fitter = fitter_class(
        phas,
        bkgds.to_list(),
        rsps.to_list(),
        method='TNC',
    )

    # TNC limits optimization by function evaluations rather than iterations, so
    # use ``maxfun`` to control the optimizer budget.
    fitter.fit(spectral_model, options={'maxfun': 10000})

    print(f"Fit statistic: {fitter.statistic}")
    print(f"Degrees of freedom: {fitter.dof}")

    plot_path = _plot_time_integrated_fit(
        session,
        fitter,
        src_range,
        model_name,
        statistic_name,
    )

    parameters = _print_fit_parameters(
        fitter,
        spectral_model,
        confidence_level=0.9,
    )

    # Extend the fluence integration to the configured BGO upper energy bound
    # when BGO data are included; otherwise use the NaI fitting range.
    fluence_emax = (
        cfg.bgo_emax
        if cfg.use_bgo
        else cfg.nai_emax
    )

    fluence = _print_fluence(
        fitter,
        src_range,
        energy_range=(cfg.nai_emin, fluence_emax),
        confidence_level=0.9,
    )

    _save_spectral_fit_config(
        session,
        analysis_mode,
        model_name,
        statistic_name,
        src_range,
        detectors,
        fitter,
        parameters,
        fluence,
        plot_path,
    )

    return SpectralFitResult(
        mode=analysis_mode,
        model_name=model_name,
        statistic_name=statistic_name,
        src_range=src_range,
        detectors=detectors,
        fitter=fitter,
        model=spectral_model,
        parameters=parameters,
        fluence=fluence,
    )


def _fit_best_model_for_src_range(
    session,
    src_range: Tuple[float, float],
    statistic: str,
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
    )
    comptonized_result = _fit_time_integrated_single_model(
        session,
        model="comptonized",
        statistic=statistic,
        src_range=src_range,
    )
    band_result = _fit_time_integrated_single_model(
        session,
        model="band",
        statistic=statistic,
        src_range=src_range,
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

    _save_best_fit_comparison_config(
        session,
        "time_resolved",
        src_range,
        statistic,
        powerlaw_result,
        comptonized_result,
        band_result,
        selected_result,
        delta_pl_comp,
        delta_comp_band,
    )

    return selected_result


def _run_time_integrated(
    session,
    model: str = "comptonized",
    statistic: str = "pstat",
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
        )

    return _fit_time_integrated_single_model(
        session,
        model=model,
        statistic=statistic,
    )


def _fit_time_integrated_best_model(
    session,
    statistic: str,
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
    )
    comptonized_result = _fit_time_integrated_single_model(
        session,
        model="comptonized",
        statistic=statistic,
    )
    band_result = _fit_time_integrated_single_model(
        session,
        model="band",
        statistic=statistic,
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

    _save_best_fit_comparison_config(
        session,
        "time_integrated",
        selected_result.src_range,
        statistic,
        powerlaw_result,
        comptonized_result,
        band_result,
        selected_result,
        delta_pl_comp,
        delta_comp_band,
    )

    return selected_result


def _run_time_resolved(
    session,
    model: str = "comptonized",
    statistic: str = "pstat",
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
            )
        else:
            result = _fit_time_integrated_single_model(
                session,
                model=model,
                statistic=statistic,
                src_range=src_range,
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
    interval_mode: str = None,
    interval_input=None,
) -> SpectralFitResult:

    """Run time-integrated or time-resolved spectral fitting.

    Args:
        session (dict): Shared analysis state containing the required
            preprocessing and timing products.
        mode (str): Spectral-analysis mode, either ``"time_integrated"`` or
            ``"time_resolved"``.
        model (str): Spectral model to fit, or ``"best_fit"`` to compare
            supported candidate models.
        statistic (str): Fit statistic to use.
        interval_mode (str, optional): Time-resolved interval definition mode.
        interval_input (dict, optional): User-defined interval settings for
            time-resolved fitting.

    Returns:
        SpectralFitResult: Completed spectral-analysis result.

    Raises:
        ValueError: If the requested analysis mode is unsupported.
    """

    mode = mode.lower()

    if mode == "time_integrated":
        return _run_time_integrated(
            session,
            model=model,
            statistic=statistic,
        )

    elif mode == "time_resolved":
        return _run_time_resolved(
            session,
            model=model,
            statistic=statistic,
            interval_mode=interval_mode,
            interval_input=interval_input,
        )

    else:
        raise ValueError(
            "mode must be one of: 'time_integrated', 'time_resolved'"
        )