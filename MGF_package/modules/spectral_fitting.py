from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Tuple
import re

import numpy as np

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from gdt.missions.fermi.gbm.tte import GbmTte
from gdt.missions.fermi.gbm.collection import GbmDetectorCollection
from gdt.missions.fermi.gbm.response import GbmRsp2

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


@dataclass
class SpectralFitResult:
    mode: str
    model_name: str
    statistic_name: str
    src_range: Tuple[float, float]
    detectors: List[str]
    fitter: Any
    model: Any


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
    Likelihood for Poisson source + known background.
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
        elif name.endswith(".rsp2"):
            rsp2_map[det] = f

    common = sorted(set(tte_map) & set(rsp2_map))
    return common, tte_map, rsp2_map


def _load_detector_collections(burst_dir: Path):
    detectors, tte_map, rsp2_map = _find_tte_and_rsp2_files(burst_dir)

    if not detectors:
        raise RuntimeError(f"No matched TTE/RSP2 detector pairs found in {burst_dir}")

    tte_objs = [GbmTte.open(str(tte_map[det])) for det in detectors]
    rsp2_objs = [GbmRsp2.open(str(rsp2_map[det])) for det in detectors]

    tte_files = GbmDetectorCollection.from_list(tte_objs, names=detectors)
    rsp_files = GbmDetectorCollection.from_list(rsp2_objs, names=detectors)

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

    modelplot.ax.set_ylim(1e-4, 1e2)
    modelplot.ax.set_xlim(0, 2000)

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

    plt.tight_layout()
    # plt.savefig(outfile, dpi=500)
    plt.show()

    print(f"Saved spectral fit plot: {outfile}")


def _fit_time_integrated_single_model(
    session,
    model: str,
    statistic: str,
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

    src_range = _time_integrated_interval_from_bb(session)
    detectors, tte_files, rsp_files = _load_detector_collections(burst_dir)

    print("Time-integrated spectral analysis")
    print(f"Model:     {model_name}")
    print(f"Statistic: {statistic_name}")
    print(f"Interval:  ({src_range[0]:.6f}, {src_range[1]:.6f})")
    print(f"Detectors: {', '.join(detectors)}")

    # --- Detector-specific PHAIIs for background fitting ---
    phaiis = []
    rsps = []

    for tte_file, rsp_file in zip(tte_files, rsp_files):
        tte_ts = tte_file.slice_time([cfg.bkg_t0, cfg.src_t1])
        tte_phaii = tte_ts.to_phaii(bin_by_time, bb_result.dt, time_ref=0.0)
        phaiis.append(tte_phaii)
        rsps.append(rsp_file.extract_drm(atime=0.0))

    files = GbmDetectorCollection.from_list(phaiis, names=detectors)
    rsps = GbmDetectorCollection.from_list(rsps, names=detectors)

    bkgd_range = [(cfg.bkg_t0, src_range[0]), (src_range[1], cfg.src_t1)]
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

    fitter = fitter_class(phas, bkgds.to_list(), rsps.to_list())
    fitter.fit(spectral_model)

    print(f"Fit statistic: {fitter.statistic}")
    print(f"Degrees of freedom: {fitter.dof}")

    _plot_time_integrated_fit(
        session,
        fitter,
        src_range,
        model_name,
        statistic_name,
    )

    print("Best-fit parameters:")
    for i, value in enumerate(fitter.parameters):
        print(f"  par[{i}] = {value}")

    return SpectralFitResult(
        mode="time_integrated",
        model_name=model_name,
        statistic_name=statistic_name,
        src_range=src_range,
        detectors=detectors,
        fitter=fitter,
        model=spectral_model,
    )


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

    return selected_result


def _run_time_resolved(
    session,
    model: str = "comptonized",
    statistic: str = "pstat",
) -> SpectralFitResult:
    raise NotImplementedError("Time-resolved spectral fitting is not built yet.")


def run(
    session,
    mode: str = "time_integrated",
    model: str = "comptonized",
    statistic: str = "pstat",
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
        )

    else:
        raise ValueError(
            "mode must be one of: 'time_integrated', 'time_resolved'"
        )