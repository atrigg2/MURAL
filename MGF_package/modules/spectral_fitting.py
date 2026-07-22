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
        load_burst_spectral_config,
        save_burst_spectral_config,
        burst_spectral_config_path,
    )
except ImportError:
    from config_loader import (
        load_burst_spectral_config,
        save_burst_spectral_config,
        burst_spectral_config_path,
    )


@dataclass
class SpectralFitResult:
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
    def __init__(self, pha_list, bkgd_list, rsp_list, **kwargs):
        super().__init__(pha_list, bkgd_list, rsp_list, pstat, **kwargs)

    def _eval_stat(self, set_num, src_model):
        return self._stat(
            self._data[set_num],
            src_model,
            self._exposure[set_num],
            self._back_rates[set_num],
        )


def pstat(obs_counts, mod_rates, exposure, back_rates):
    """
    Likelihood for Poisson source + known background.fitter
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

    common = sorted(set(tte_map) & set(rsp2_map))
    return common, tte_map, rsp2_map


def _load_detector_collections(burst_dir: Path, use_bgo: bool = True):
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
    bb_result = session["bb_result"]
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for spectral fitting.")

    edges = np.asarray(bb_result.edges, dtype=float)
    if len(edges) < 3:
        raise RuntimeError("Bayesian Blocks must provide at least 3 edges for an integrated interval.")

    return float(edges[1]), float(edges[-2])


def _plot_time_integrated_fit(session, fitter, src_range, model_name, statistic_name):
    prep = session["prep"]
    cfg = prep.config

    burst_name = Path(cfg.burst_dir).parent.name

    outdir = Path("OUT_DIR") / burst_name / "spectral_fit_plots" / statistic_name / model_name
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
    bb_result = session["bb_result"]
    if bb_result is None:
        raise ValueError("session['bb_result'] is required for time-resolved spectral fitting.")

    edges = np.asarray(bb_result.edges, dtype=float)
    if len(edges) < 4:
        raise RuntimeError("Bayesian Blocks must provide at least 4 edges for time-resolved BB intervals.")

    burst_edges = edges[1:-1]
    intervals = [(float(burst_edges[i]), float(burst_edges[i + 1])) for i in range(len(burst_edges) - 1)]
    return intervals


def _time_resolved_intervals_from_user_input(session, interval_input) -> List[Tuple[float, float]]:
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
    duration = float(src_range[1] - src_range[0])

    if duration <= 0:
        print("Warning: source interval duration is non-positive; fluence not calculated.")
        return None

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
    if src_range is None:
        return None

    return [round(float(src_range[0]), 6), round(float(src_range[1]), 6)]


def _fluence_to_yaml(fluence):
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
    prep = session["prep"]
    cfg = prep.config
    burst_dir = Path(cfg.burst_dir)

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
        "maxiter": 10000,
        "source_interval": _range_to_yaml(src_range),
        "background_intervals": [
            [float(cfg.bkg_t0), float(cfg.src_t0)],
            [float(cfg.src_t1), float(cfg.bkg_t1)],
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
        if hasattr(rsp_file, "extract_drm"):
            rsps.append(rsp_file.extract_drm(atime=0.0))
        else:
            rsps.append(rsp_file)

    files = GbmDetectorCollection.from_list(phaiis, names=detectors)
    rsps = GbmDetectorCollection.from_list(rsps, names=detectors)

    bkgd_range = [(cfg.bkg_t0, cfg.src_t0), (cfg.src_t1, cfg.bkg_t1)]
    backfitters = [
        BackgroundFitter.from_phaii(file, Polynomial, time_ranges=bkgd_range)
        for file in files
    ]
    backfitters = GbmDetectorCollection.from_list(backfitters, dets=files.detector())

    backfitters.fit(order=2)
    bkgds = backfitters.interpolate_bins(files.data()[0].tstart, files.data()[0].tstop)
    bkgds = GbmDetectorCollection.from_list(bkgds, dets=files.detector())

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
    fitter.fit(spectral_model, options={'maxiter': 10000})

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