#!/usr/bin/env python3
"""Convert every GBM simulation found under a user-specified events folder.

Expected input layout
---------------------
EVENTS_ROOT/
    ini/
        00001001.ini
        00002001.ini
        ...
    drm/
        auto_sim00001001/
        auto_sim00002001/
        ...
    photon/
        ph_00001001/
        ph_00002001/
        ...

For each INI file, the script:

1. Finds the matching detector response and foreground photon folders.
2. Selects good-viewing detectors from POSHIST by default.
3. Logs Earth-occulted simulations and continues.
4. Adds a reproducible synthetic constant-in-time background.
5. Writes GDT GBM TTE and response files.
6. Validates the TTE FITS round trip and PHAII binning.
7. Continues to the next simulation after a per-simulation failure.

Each successful simulation is written to:

    OUTPUT_ROOT/SIM<id>_<suffix>/data/

This is validation infrastructure. It does not modify the production analysis
program or the original simulation files.
"""

from __future__ import annotations

import argparse
import configparser
import copy
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

DEFAULT_EVENTS_ROOT = Path(
    "/gbmligo/data/injection/version2.3.0_with_drm/"
    "O3_catalog/foreground/events"
)
DETECTOR_RE = re.compile(
    r"(?:^|_)(n[0-9]|na|nb|b0|b1)(?:_|\.|$)",
    re.I,
)
DETECTORS = (
    "n0", "n1", "n2", "n3", "n4", "n5",
    "n6", "n7", "n8", "n9", "na", "nb",
    "b0", "b1",
)

# The converted TTE must provide enough off-source support for downstream
# background fitting on both sides of the injected source. Each background
# flank spans at least 10 s, scales up to 10 times the full selected-detector
# source duration, and is capped at 100 s for long bursts.
MIN_BACKGROUND_FLANK_DURATION = 10.0
BACKGROUND_FLANK_SOURCE_MULTIPLIER = 4.0
MAX_BACKGROUND_FLANK_DURATION = 100.0


class EarthOccultedError(RuntimeError):
    """The simulated source is behind the Earth."""


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)

    p.add_argument(
        "--events-root",
        type=Path,
        default=DEFAULT_EVENTS_ROOT,
        help=(
            "Folder containing ini/, drm/, and photon/ subfolders. "
            f"Default: {DEFAULT_EVENTS_ROOT}"
        ),
    )
    p.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="Root folder where converted simulation directories are written.",
    )
    p.add_argument(
        "--ini-pattern",
        default="*.ini",
        help="Filename pattern used inside EVENTS_ROOT/ini. Default: *.ini",
    )
    p.add_argument(
        "--ids",
        default=None,
        help=(
            "Optional comma-separated simulation IDs to process, for example "
            "00001001,00003001. Default: every matching INI file."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of simulations to process.",
    )
    p.add_argument(
        "--output-suffix",
        default="BG_FLOOR",
        help=(
            "Suffix used in each output folder name. "
            "Default: BG_FLOOR"
        ),
    )
    p.add_argument(
        "--occulted-log",
        type=Path,
        default=None,
        help=(
            "Earth-occultation log. Default: "
            "OUTPUT_ROOT/earth_occulted_simulations.txt"
        ),
    )
    p.add_argument(
        "--failed-log",
        type=Path,
        default=None,
        help=(
            "Conversion-failure log. Default: "
            "OUTPUT_ROOT/failed_simulations.txt"
        ),
    )
    p.add_argument(
        "--completed-log",
        type=Path,
        default=None,
        help=(
            "Successful-conversion log. Default: "
            "OUTPUT_ROOT/completed_simulations.txt"
        ),
    )

    p.add_argument(
        "--detectors",
        default=None,
        help=(
            "Optional comma-separated detector subset applied to every "
            "simulation, for example n0,n1,n3,b0. This disables automatic "
            "POSHIST detector selection."
        ),
    )
    p.add_argument(
        "--no-poshist-selection",
        action="store_true",
        help=(
            "Convert every detector with both an NPY and response instead of "
            "selecting good-viewing detectors from POSHIST."
        ),
    )
    p.add_argument(
        "--nai-max-angle",
        type=float,
        default=60.0,
        help="Maximum NaI source-detector angle in degrees. Default: 60.",
    )
    p.add_argument(
        "--bgo-selection",
        choices=("best", "all", "none"),
        default="best",
        help=(
            "Automatic BGO selection: best, all, or none. Default: best."
        ),
    )

    p.add_argument(
        "--nai-background-rate",
        type=float,
        default=1000.0,
        help="Total NaI background rate across all channels. Default: 1000 counts/s.",
    )
    p.add_argument(
        "--bgo-background-rate",
        type=float,
        default=1000.0,
        help="Total BGO background rate across all channels. Default: 1000 counts/s.",
    )
    p.add_argument(
        "--background-distribution",
        choices=("Poisson", "Gaussian"),
        default="Poisson",
        help="Background count distribution. Default: Poisson.",
    )
    p.add_argument(
        "--background-sample-period",
        type=float,
        default=0.001,
        help="Background simulator sampling period. Default: 0.001 s.",
    )
    p.add_argument(
        "--background-shape",
        choices=("smooth", "flat-channel"),
        default="smooth",
        help="Synthetic detector-count spectrum. Default: smooth.",
    )
    p.add_argument(
        "--nai-background-index",
        type=float,
        default=1.4,
        help="Smooth NaI background power-law index. Default: 1.4.",
    )
    p.add_argument(
        "--bgo-background-index",
        type=float,
        default=1.2,
        help="Smooth BGO background power-law index. Default: 1.2.",
    )
    p.add_argument(
        "--nai-background-emin",
        type=float,
        default=8.0,
        help="Lower NaI background energy bound. Default: 8 keV.",
    )
    p.add_argument(
        "--nai-background-emax",
        type=float,
        default=900.0,
        help="Upper NaI background energy bound. Default: 900 keV.",
    )
    p.add_argument(
        "--bgo-background-emin",
        type=float,
        default=200.0,
        help="Lower BGO background energy bound. Default: 200 keV.",
    )
    p.add_argument(
        "--bgo-background-emax",
        type=float,
        default=40000.0,
        help="Upper BGO background energy bound. Default: 40000 keV.",
    )
    p.add_argument(
        "--minimum-channel-rate",
        type=float,
        default=0.5,
        help=(
            "Minimum synthetic background rate assigned to every calibrated "
            "channel before renormalization. Default: 0.5 counts/s/channel."
        ),
    )
    p.add_argument(
        "--background-fractional-uncertainty",
        type=float,
        default=0.05,
        help=(
            "Per-channel fractional rate uncertainty used only for Gaussian "
            "background simulation. Default: 0.05."
        ),
    )
    p.add_argument(
        "--seed",
        type=int,
        default=1001,
        help=(
            "Base random seed. The simulation ID and detector are mixed into "
            "this seed so different bursts receive different reproducible "
            "background realizations. Default: 1001."
        ),
    )
    p.add_argument(
        "--no-background",
        action="store_true",
        help="Disable simulated background.",
    )
    p.add_argument("--event-deadtime", type=float, default=2.6e-6)
    p.add_argument("--overflow-deadtime", type=float, default=1.0e-5)
    p.add_argument(
        "--gti-padding",
        type=float,
        default=0.0,
        help=(
            "Extra GTI padding applied only with --no-background. "
            "Default: 0 s."
        ),
    )
    p.add_argument("--test-bin-width", type=float, default=0.064)
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing converted outputs.",
    )

    return p.parse_args()


def detector_from_name(path: Path) -> Optional[str]:
    match = DETECTOR_RE.search(path.name)
    return match.group(1).lower() if match else None


def load_ini(path: Path) -> dict[str, str]:
    text = path.read_text()
    parser = configparser.ConfigParser()
    try:
        parser.read_string(text)
    except configparser.MissingSectionHeaderError:
        parser.read_string("[simulation]\n" + text)
    result: dict[str, str] = {}
    for section in parser.sections():
        result.update({k.lower(): v for k, v in parser.items(section)})
    result.update({k.lower(): v for k, v in parser.defaults().items()})
    return result


def optional_float(mapping: dict[str, str], *names: str) -> Optional[float]:
    for name in names:
        try:
            return float(mapping[name.lower()])
        except (KeyError, TypeError, ValueError):
            pass
    return None


def poshist_path_from_ini(
    ini_values: dict[str, str],
    ini_path: Path,
) -> Path:
    """Find and resolve a POSHIST file path stored in the INI."""
    preferred_keys = (
        "poshist",
        "poshist_path",
        "poshist_file",
        "poshist_filepath",
    )

    raw_value = None
    matched_key = None

    for key in preferred_keys:
        value = ini_values.get(key)
        if value:
            raw_value = value
            matched_key = key
            break

    if raw_value is None:
        for key, value in ini_values.items():
            if "poshist" in key.lower() and str(value).strip():
                raw_value = value
                matched_key = key
                break

    if raw_value is None:
        raise KeyError(
            "No INI key containing 'poshist' was found. "
            f"Available keys: {sorted(ini_values)}"
        )

    cleaned = str(raw_value).strip().strip('"').strip("'")
    candidate = Path(cleaned).expanduser()

    candidates = [candidate]
    if not candidate.is_absolute():
        candidates.insert(0, ini_path.parent / candidate)

    for path in candidates:
        resolved = path.resolve()
        if resolved.is_file():
            print(f"POSHIST INI key: {matched_key}")
            return resolved

    raise FileNotFoundError(
        f"POSHIST path from INI key {matched_key!r} was not found: "
        f"{raw_value!r}"
    )


def _scalar_bool(value: Any) -> bool:
    array = np.asarray(value)
    if array.size == 0:
        raise ValueError("Expected a scalar visibility value.")
    return bool(array.reshape(-1)[0])


def _angle_degrees(value: Any) -> float:
    if hasattr(value, "to_value"):
        array = np.asarray(value.to_value("deg"), dtype=float)
    else:
        array = np.asarray(value, dtype=float)

    if array.size == 0:
        raise ValueError("Expected a scalar detector angle.")

    return float(array.reshape(-1)[0])


def select_detectors_from_poshist(
    poshist_path: Path,
    ra: float,
    dec: float,
    met: float,
    available_detectors: list[str],
    nai_max_angle: float,
    bgo_selection: str,
) -> tuple[list[str], dict[str, float], bool]:
    """Select well-viewing detectors at the source position and MET."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    from gdt.missions.fermi.gbm.poshist import GbmPosHist
    from gdt.missions.fermi.time import Time

    source = SkyCoord(
        ra=float(ra) * u.deg,
        dec=float(dec) * u.deg,
        frame="icrs",
    )
    observation_time = Time(float(met), format="fermi")

    poshist = GbmPosHist.open(str(poshist_path))

    try:
        spacecraft_frames = poshist.get_spacecraft_frame()

        coverage_start = float(
            spacecraft_frames.obstime[0].fermi
        )
        coverage_stop = float(
            spacecraft_frames.obstime[-1].fermi
        )

        if not coverage_start <= float(met) <= coverage_stop:
            raise ValueError(
                f"MET {met} is outside POSHIST coverage "
                f"({coverage_start}, {coverage_stop})."
            )

        frame = spacecraft_frames.at(observation_time)

        source_visible = _scalar_bool(
            frame.location_visible(source)
        )

        if not source_visible:
            raise EarthOccultedError(
                "The injected source is Earth-occulted at the selected MET."
            )

        angles = {
            detector: _angle_degrees(
                frame.detector_angle(detector, source)
            )
            for detector in available_detectors
        }
    finally:
        poshist.close()

    selected_nai = [
        detector
        for detector in available_detectors
        if detector.startswith("n")
        and angles[detector] <= nai_max_angle
    ]

    available_bgo = [
        detector
        for detector in ("b0", "b1")
        if detector in available_detectors
    ]

    selected_bgo: list[str] = []

    if bgo_selection == "best" and available_bgo:
        selected_bgo = [
            min(available_bgo, key=lambda det: angles[det])
        ]
    elif bgo_selection == "all":
        selected_bgo = available_bgo
    elif bgo_selection != "none":
        raise ValueError(
            "bgo_selection must be 'best', 'all', or 'none'."
        )

    selected = selected_nai + selected_bgo

    if not selected_nai:
        raise RuntimeError(
            f"No NaI detector is within {nai_max_angle:.1f} degrees "
            "of the source."
        )

    print("\nPOSHIST viewing-angle selection")
    print(f"  POSHIST: {poshist_path}")
    print(f"  source:  RA={ra:.6f} deg, Dec={dec:.6f} deg")
    print(f"  MET:     {met:.6f}")
    print(f"  visible: {source_visible}")
    print(f"  NaI maximum angle: {nai_max_angle:.1f} deg")
    print("  detector angles:")

    for detector in sorted(
        angles,
        key=lambda det: (angles[det], det),
    ):
        marker = "SELECTED" if detector in selected else "excluded"
        print(
            f"    {detector}: {angles[detector]:7.3f} deg  "
            f"{marker}"
        )

    return selected, angles, source_visible


def payload(path: Path) -> dict[str, Any]:
    raw = np.load(path, allow_pickle=True)
    if raw.shape != () or raw.dtype != object:
        raise TypeError(f"{path}: expected a scalar object array, got shape={raw.shape}, dtype={raw.dtype}")
    data = raw.item()
    if not isinstance(data, dict):
        raise TypeError(f"{path}: stored object is not a dictionary")
    if "EVENTS" not in data or "TRIGTIME" not in data:
        raise KeyError(f"{path}: required EVENTS/TRIGTIME keys are missing")
    events = np.asarray(data["EVENTS"])
    if events.dtype.names is None or not {"TIME", "PHA"}.issubset(events.dtype.names):
        raise TypeError(f"{path}: EVENTS must be structured with TIME and PHA fields")
    return data


def relative_times(raw_times: np.ndarray, trigtime: float) -> tuple[np.ndarray, str]:
    times = np.asarray(raw_times, dtype=np.float64).copy()
    if times.size == 0 or not np.all(np.isfinite(times)):
        raise ValueError("EVENTS.TIME is empty or contains non-finite values")
    if float(np.median(np.abs(times))) > 1.0e7:
        return times - trigtime, "absolute MET converted to trigger-relative"
    return times, "already trigger-relative"


def dynamic_background_window(
    source_start: float,
    source_stop: float,
) -> tuple[float, float, float, float, float]:
    """Return source duration, flank duration, total support, and bounds."""
    source_start = float(source_start)
    source_stop = float(source_stop)

    if not np.isfinite(source_start) or not np.isfinite(source_stop):
        raise ValueError("Source interval contains non-finite values.")
    if source_stop < source_start:
        raise ValueError(
            f"Invalid source interval: {source_start} to {source_stop}"
        )

    source_duration = source_stop - source_start

    # Provide substantial off-source data independently on both sides of the
    # injected transient. This is required for stable polynomial background
    # fitting, especially for very short simulated bursts.
    background_flank = min(
        max(
            MIN_BACKGROUND_FLANK_DURATION,
            BACKGROUND_FLANK_SOURCE_MULTIPLIER * source_duration,
        ),
        MAX_BACKGROUND_FLANK_DURATION,
    )

    background_start = source_start - background_flank
    background_stop = source_stop + background_flank
    support_duration = background_stop - background_start

    return (
        source_duration,
        background_flank,
        support_duration,
        background_start,
        background_stop,
    )


def json_safe(value: Any) -> Any:
    """Recursively convert NumPy/path values into JSON-serializable objects."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def response_detector(path: Path) -> Optional[str]:
    detector = detector_from_name(path)
    if detector:
        return detector
    try:
        from astropy.io import fits
        from gdt.missions.fermi.gbm.detectors import GbmDetectors
        with fits.open(path, memmap=False) as hdul:
            detnam = next((h.header.get("DETNAM") for h in hdul if h.header.get("DETNAM")), None)
        if detnam:
            try:
                return GbmDetectors.from_full_name(str(detnam)).name
            except Exception:
                return GbmDetectors.from_str(str(detnam)).name
    except Exception:
        pass
    return None


def unique_map(paths: list[Path], label: str, use_header: bool = False) -> dict[str, Path]:
    grouped: dict[str, list[Path]] = {}
    for path in paths:
        detector = response_detector(path) if use_header else detector_from_name(path)
        if detector:
            grouped.setdefault(detector, []).append(path)
    bad = {det: items for det, items in grouped.items() if len(items) != 1}
    if bad:
        detail = "\n".join(f"  {det}: {[str(x) for x in items]}" for det, items in bad.items())
        raise RuntimeError(f"Expected exactly one {label} per detector:\n{detail}")
    return {det: items[0] for det, items in grouped.items()}


def open_response(path: Path):
    from gdt.missions.fermi.gbm.response import GbmRsp, GbmRsp2
    return GbmRsp2.open(str(path)) if path.name.lower().endswith(".rsp2") else GbmRsp.open(str(path))


def ebounds_from_response(response):
    ebounds = getattr(response, "ebounds", None)
    if ebounds is None and hasattr(response, "__getitem__"):
        ebounds = response[0].ebounds
    if ebounds is None:
        raise RuntimeError("Could not obtain EBOUNDS from response")
    return copy.deepcopy(ebounds)


def set_all(headers, key: str, value: Any) -> None:
    for header in headers:
        try:
            header[key] = value
        except Exception:
            pass


def headers_for(simulation_id: str, detector: str, filename: str,
                rsp_name: str, trigtime: float, rel_start: float,
                rel_stop: float, num_channels: int, ra: Optional[float],
                dec: Optional[float], event_deadtime: float):
    from gdt.missions.fermi.gbm.detectors import GbmDetectors
    from gdt.missions.fermi.gbm.headers import TteTriggerHeaders
    headers = TteTriggerHeaders()
    values = {
        "DETNAM": GbmDetectors.from_str(detector).full_name,
        "TSTART": trigtime + rel_start,
        "TSTOP": trigtime + rel_stop,
        "TRIGTIME": trigtime,
        "OBJECT": f"SIM{simulation_id}",
        "DETCHANS": int(num_channels),
    }
    if ra is not None:
        values["RA_OBJ"] = float(ra)
    if dec is not None:
        values["DEC_OBJ"] = float(dec)
    for key, value in values.items():
        set_all(headers, key, value)
    headers["PRIMARY"]["FILETYPE"] = "TTE"
    headers["PRIMARY"]["DATATYPE"] = "TTE"
    headers["PRIMARY"]["FILENAME"] = filename
    headers["EVENTS"]["RESPFILE"] = rsp_name
    headers["EVENTS"]["EVT_DEAD"] = float(event_deadtime)
    return headers


def copy_file(source: Path, destination: Path, overwrite: bool) -> None:
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"{destination} exists; rerun with --overwrite")
        destination.unlink()
    shutil.copy2(source, destination)


def _integrated_powerlaw_weights(
    low_edges: np.ndarray,
    high_edges: np.ndarray,
    emin: float,
    emax: float,
    index: float,
) -> np.ndarray:
    """
    Integrate E**(-index) over the portion of each calibrated channel that
    overlaps [emin, emax].
    """
    lo = np.maximum(np.asarray(low_edges, dtype=float), float(emin))
    hi = np.minimum(np.asarray(high_edges, dtype=float), float(emax))

    weights = np.zeros_like(lo, dtype=float)
    mask = hi > lo

    if np.isclose(index, 1.0):
        weights[mask] = np.log(hi[mask] / lo[mask])
    else:
        exponent = 1.0 - float(index)
        weights[mask] = (
            np.power(hi[mask], exponent)
            - np.power(lo[mask], exponent)
        ) / exponent

    weights[~np.isfinite(weights)] = 0.0
    weights[weights < 0.0] = 0.0
    return weights


def background_spectrum(
    detector: str,
    ebounds,
    total_rate: float,
    args: argparse.Namespace,
):
    """
    Construct the per-channel BackgroundSpectrum required by
    TteBackgroundSimulator.

    The earlier simulation used bkgd.integrate_time(...), which supplied a
    fitted per-channel count-rate spectrum. No fitted background is available
    here, so this function creates an explicit synthetic replacement. The
    default is a smooth energy-dependent detector-count spectrum rather than
    equal counts in every channel.
    """
    from gdt.core.background.primitives import BackgroundSpectrum

    total_rate = float(total_rate)
    if total_rate <= 0.0:
        raise ValueError("Background rate must be positive.")

    low_edges = np.asarray(ebounds.low_edges(), dtype=float)
    high_edges = np.asarray(ebounds.high_edges(), dtype=float)
    num_channels = int(ebounds.num_intervals)

    if detector.startswith("b"):
        active_emin = float(args.bgo_background_emin)
        active_emax = float(args.bgo_background_emax)
        spectral_index = float(args.bgo_background_index)
    else:
        active_emin = float(args.nai_background_emin)
        active_emax = float(args.nai_background_emax)
        spectral_index = float(args.nai_background_index)

    overlap = (
        (high_edges > active_emin)
        & (low_edges < active_emax)
    )

    if not np.any(overlap):
        raise ValueError(
            f"{detector}: no EBOUNDS channels overlap the requested "
            f"background range {active_emin}-{active_emax} keV."
        )

    if args.background_shape == "flat-channel":
        weights = overlap.astype(float)
    else:
        weights = _integrated_powerlaw_weights(
            low_edges,
            high_edges,
            active_emin,
            active_emax,
            spectral_index,
        )

    weight_sum = float(weights.sum())
    if not np.isfinite(weight_sum) or weight_sum <= 0.0:
        raise ValueError(
            f"{detector}: invalid synthetic background spectral weights."
        )

    rates = total_rate * weights / weight_sum

    minimum_channel_rate = float(args.minimum_channel_rate)

    if minimum_channel_rate < 0.0:
        raise ValueError("--minimum-channel-rate cannot be negative.")

    rates = np.maximum(rates, minimum_channel_rate)
    rates *= total_rate / float(rates.sum())

    fractional_uncertainty = float(
        args.background_fractional_uncertainty
    )
    rate_uncertainty = rates * fractional_uncertainty

    # BackgroundSpectrum exposure is metadata here. TteBackgroundSimulator
    # reconstructs the spectrum with one sample-period exposure per channel.
    exposure = np.ones(num_channels, dtype=float)

    spectrum = BackgroundSpectrum(
        rates,
        rate_uncertainty,
        low_edges,
        high_edges,
        exposure,
    )

    return spectrum, {
        "active_energy_range_kev": [active_emin, active_emax],
        "spectral_index": spectral_index,
        "shape": args.background_shape,
        "rate_sum_counts_per_second": float(rates.sum()),
        "nonzero_channels": int(np.count_nonzero(rates)),
        "minimum_channel_rate_before_renormalization": minimum_channel_rate,
        "fractional_rate_uncertainty": fractional_uncertainty,
    }


def simulate_background_events(
    simulation_id: str,
    detector: str,
    ebounds,
    background_start: float,
    background_stop: float,
    args: argparse.Namespace,
):
    """
    Simulate a constant-in-time background EventList.

    This intentionally calls simulate() rather than to_tte(). The source and
    background EventLists are merged first, and one final GbmTte is then
    created with one exact GTI and one consistent header set.
    """
    from gdt.core.simulate.profiles import constant
    from gdt.core.simulate.tte import TteBackgroundSimulator

    total_rate = (
        float(args.bgo_background_rate)
        if detector.startswith("b")
        else float(args.nai_background_rate)
    )

    detector_seed = np.random.SeedSequence(
        [
            int(args.seed),
            int(simulation_id),
            int(DETECTORS.index(detector)),
        ]
    )
    rng = np.random.default_rng(detector_seed)

    back_spec, spectrum_info = background_spectrum(
        detector,
        ebounds,
        total_rate,
        args,
    )

    back_sim = TteBackgroundSimulator(
        back_spec,
        args.background_distribution,
        constant,
        (1.0,),
        sample_period=float(args.background_sample_period),
        deadtime=float(args.event_deadtime),
        rng=rng,
    )

    background_events = back_sim.simulate(
        float(background_start),
        float(background_stop),
    )

    # The simulator can return an event a very small amount beyond the
    # requested stop. Enforce the dynamically selected interval exactly.
    background_events = background_events.time_slice(
        float(background_start),
        float(background_stop),
    )

    return background_events, total_rate, spectrum_info


def convert(simulation_id: str, detector: str, npy_path: Path,
            rsp_path: Path, output: Path, ini_ra: Optional[float],
            ini_dec: Optional[float],
            background_start: float,
            background_stop: float,
            args: argparse.Namespace) -> dict[str, Any]:
    from gdt.core.binning.unbinned import bin_by_time
    from gdt.core.data_primitives import EventList, Gti
    from gdt.missions.fermi.gbm.tte import GbmTte

    data = payload(npy_path)
    events = np.asarray(data["EVENTS"])
    trigtime = float(data["TRIGTIME"])

    # These are already the detector-count events from the Norris-pulse source
    # simulation. They must not be passed through TteSourceSimulator again.
    source_times, interpretation = relative_times(
        events["TIME"],
        trigtime,
    )
    source_channels = np.asarray(
        events["PHA"],
        dtype=np.int64,
    ).copy()

    if source_times.size == 0:
        raise ValueError(f"{detector}: source event list is empty")
    if np.any(source_channels < 0):
        raise ValueError(f"{detector}: negative PHA channel")

    order = np.argsort(source_times, kind="stable")
    source_times = source_times[order]
    source_channels = source_channels[order]

    response = open_response(rsp_path)
    try:
        ebounds = ebounds_from_response(response)
        num_channels = int(ebounds.num_intervals)
    finally:
        response.close()

    if int(source_channels.max()) >= num_channels:
        raise ValueError(
            f"{detector}: max PHA={int(source_channels.max())}, "
            f"response channels={num_channels}"
        )

    source_event_list = EventList(
        times=source_times,
        channels=source_channels,
        ebounds=copy.deepcopy(ebounds),
    )

    source_start = float(source_times.min())
    source_stop = float(source_times.max())

    background_count = 0
    background_rate = None
    background_info = None

    if args.no_background:
        combined_events = source_event_list
        output_start = source_start - float(args.gti_padding)
        output_stop = source_stop + float(args.gti_padding)
    else:
        background_events, background_rate, background_info = (
            simulate_background_events(
                simulation_id,
                detector,
                copy.deepcopy(ebounds),
                background_start,
                background_stop,
                args,
            )
        )
        background_count = int(background_events.size)

        combined_events = EventList.merge(
            [source_event_list, background_events],
            sort=True,
            force_unique=True,
        )

        # The TTE/GTI must have exactly the same temporal support as the
        # dynamically simulated background. The dynamic window already
        # encloses the complete multi-detector injected source interval.
        output_start = float(background_start)
        output_stop = float(background_stop)

    if output_stop <= output_start:
        raise ValueError(
            f"{detector}: invalid output interval "
            f"{output_start} to {output_stop}"
        )

    full_gti = Gti.from_list(
        [(output_start, output_stop)]
    )

    rsp_suffix = (
        ".rsp2"
        if rsp_path.name.lower().endswith(".rsp2")
        else ".rsp"
    )
    rsp_name = (
        f"glg_cspec_{detector}_sim{simulation_id}_v00"
        f"{rsp_suffix}"
    )
    rsp_output = output / rsp_name
    copy_file(
        rsp_path,
        rsp_output,
        args.overwrite,
    )

    tte_name = (
        f"glg_tte_{detector}_sim{simulation_id}_v00.fit"
    )
    tte_output = output / tte_name

    if tte_output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{tte_output} exists; rerun with --overwrite"
            )
        tte_output.unlink()

    ra = data.get("RA", ini_ra)
    dec = data.get("DEC", ini_dec)

    headers = headers_for(
        simulation_id,
        detector,
        tte_name,
        rsp_name,
        trigtime,
        output_start,
        output_stop,
        num_channels,
        float(ra) if ra is not None else None,
        float(dec) if dec is not None else None,
        args.event_deadtime,
    )

    total_tte = GbmTte.from_data(
        combined_events,
        gti=full_gti,
        trigger_time=trigtime,
        filename=tte_name,
        headers=headers,
        event_deadtime=float(args.event_deadtime),
        overflow_deadtime=float(args.overflow_deadtime),
    )

    expected_times = np.asarray(
        total_tte.data.times,
        dtype=float,
    ).copy()
    expected_channels = np.asarray(
        total_tte.data.channels,
        dtype=np.int64,
    ).copy()

    total_tte.write(
        output,
        filename=tte_name,
    )

    reopened = GbmTte.open(str(tte_output))

    try:
        reopened_times = np.asarray(
            reopened.data.times,
            dtype=float,
        )
        reopened_channels = np.asarray(
            reopened.data.channels,
            dtype=np.int64,
        )

        if reopened_times.size != expected_times.size:
            raise AssertionError(
                f"{detector}: event count changed after FITS round trip"
            )

        if not np.allclose(
            reopened_times,
            expected_times,
            rtol=0.0,
            atol=1.0e-7,
        ):
            raise AssertionError(
                f"{detector}: event times changed after FITS round trip"
            )

        if not np.array_equal(
            reopened_channels,
            expected_channels,
        ):
            raise AssertionError(
                f"{detector}: channels changed after FITS round trip"
            )

        phaii = reopened.to_phaii(
            bin_by_time,
            float(args.test_bin_width),
            time_ref=0.0,
        )
        binned_counts = int(
            np.sum(phaii.data.counts)
        )

        if binned_counts != int(expected_times.size):
            raise AssertionError(
                f"{detector}: binned counts={binned_counts}, "
                f"events={expected_times.size}"
            )

        before_source = int(
            np.count_nonzero(
                reopened_times < source_start
            )
        )
        after_source = int(
            np.count_nonzero(
                reopened_times > source_stop
            )
        )

        if not args.no_background:
            if background_count == 0:
                raise AssertionError(
                    f"{detector}: simulated background is empty"
                )
            if before_source == 0 or after_source == 0:
                raise AssertionError(
                    f"{detector}: simulated background did not produce "
                    "events on both sides of the source"
                )

        check = {
            "detector": reopened.detector,
            "events": int(reopened_times.size),
            "source_events": int(source_times.size),
            "background_events": int(background_count),
            "events_before_source": before_source,
            "events_after_source": after_source,
            "source_time_range": [source_start, source_stop],
            "relative_time_range": [
                float(reopened.time_range[0]),
                float(reopened.time_range[1]),
            ],
            "gti": reopened.gti.as_list(),
            "channels": int(reopened.num_chans),
            "energy_range_kev": [
                float(reopened.energy_range[0]),
                float(reopened.energy_range[1]),
            ],
            "trigtime": float(reopened.trigtime),
            "binned_counts": binned_counts,
        }
    finally:
        reopened.close()

    truth = {}
    for key, value in data.items():
        if key == "EVENTS":
            continue
        if isinstance(value, np.generic):
            value = value.item()
        if isinstance(value, (str, int, float, bool)):
            truth[str(key)] = value
        elif isinstance(value, dict):
            truth[str(key)] = json_safe(value)

    return {
        "detector": detector,
        "source_npy": str(npy_path),
        "source_response": str(rsp_path),
        "output_tte": str(tte_output),
        "output_response": str(rsp_output),
        "time_interpretation": interpretation,
        "input_pha_range": [
            int(source_channels.min()),
            int(source_channels.max()),
        ],
        "background": {
            "enabled": not args.no_background,
            "distribution": (
                None if args.no_background
                else args.background_distribution
            ),
            "total_rate_counts_per_second": background_rate,
            "start": (
                None
                if args.no_background
                else float(background_start)
            ),
            "stop": (
                None
                if args.no_background
                else float(background_stop)
            ),
            "sample_period": (
                None
                if args.no_background
                else float(args.background_sample_period)
            ),
            "seed": (
                None
                if args.no_background
                else int(args.seed)
            ),
            "spectrum": background_info,
        },
        "truth": truth,
        "validation": check,
    }


def validate_args(args: argparse.Namespace) -> None:
    if min(
        args.event_deadtime,
        args.overflow_deadtime,
        args.gti_padding,
    ) < 0:
        raise ValueError(
            "Deadtimes and GTI padding must be non-negative."
        )

    if args.test_bin_width <= 0:
        raise ValueError("--test-bin-width must be positive.")

    if args.background_sample_period <= 0:
        raise ValueError(
            "--background-sample-period must be positive."
        )

    if args.background_fractional_uncertainty < 0:
        raise ValueError(
            "--background-fractional-uncertainty cannot be negative."
        )

    if args.minimum_channel_rate < 0:
        raise ValueError(
            "--minimum-channel-rate cannot be negative."
        )

    if args.nai_background_index <= 0:
        raise ValueError(
            "--nai-background-index must be positive."
        )

    if args.bgo_background_index <= 0:
        raise ValueError(
            "--bgo-background-index must be positive."
        )

    if args.nai_background_emax <= args.nai_background_emin:
        raise ValueError(
            "--nai-background-emax must exceed "
            "--nai-background-emin."
        )

    if args.bgo_background_emax <= args.bgo_background_emin:
        raise ValueError(
            "--bgo-background-emax must exceed "
            "--bgo-background-emin."
        )

    if not args.no_background:
        if args.nai_background_rate <= 0:
            raise ValueError(
                "--nai-background-rate must be positive."
            )

        if args.bgo_background_rate <= 0:
            raise ValueError(
                "--bgo-background-rate must be positive."
            )

        if (
            args.minimum_channel_rate > 0
            and args.nai_background_rate
            <= args.minimum_channel_rate * 128
        ):
            raise ValueError(
                "--nai-background-rate must exceed 128 times "
                "--minimum-channel-rate."
            )

        if (
            args.minimum_channel_rate > 0
            and args.bgo_background_rate
            <= args.minimum_channel_rate * 128
        ):
            raise ValueError(
                "--bgo-background-rate must exceed 128 times "
                "--minimum-channel-rate."
            )

    if not 0.0 < args.nai_max_angle <= 180.0:
        raise ValueError(
            "--nai-max-angle must be greater than 0 and at most 180."
        )

    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be positive.")


def simulation_id_from_ini(ini_path: Path) -> str:
    simulation_id = ini_path.stem.strip()

    if not simulation_id.isdigit():
        raise ValueError(
            f"INI filename must have a numeric stem: {ini_path.name}"
        )

    return simulation_id


def append_unique_log(
    log_path: Path,
    simulation_id: str,
    line: str,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    existing = []

    if log_path.exists():
        existing = log_path.read_text().splitlines()

    prefix = f"SIM{simulation_id}\t"

    if any(item.startswith(prefix) for item in existing):
        return

    with log_path.open("a") as handle:
        handle.write(line.rstrip() + "\n")


def output_directory(
    output_root: Path,
    simulation_id: str,
    suffix: str,
) -> Path:
    cleaned_suffix = suffix.strip().strip("_")

    folder_name = f"SIM{simulation_id}"

    if cleaned_suffix:
        folder_name += f"_{cleaned_suffix}"

    return output_root / folder_name / "data"


def convert_one_simulation(
    simulation_id: str,
    ini: Path,
    rsp_dir: Path,
    photon_dir: Path,
    output: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    for path, label in (
        (ini, "INI"),
        (rsp_dir, "RSP directory"),
        (photon_dir, "photon directory"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} not found: {path}")

    output.mkdir(parents=True, exist_ok=True)

    ini_values = load_ini(ini)
    ini_ra = optional_float(
        ini_values,
        "ra",
        "source_ra",
        "ra_obj",
    )
    ini_dec = optional_float(
        ini_values,
        "dec",
        "source_dec",
        "dec_obj",
    )

    npy_map = unique_map(
        sorted(photon_dir.rglob("*.npy")),
        "NPY file",
    )
    rsp_map = unique_map(
        sorted(
            [
                *rsp_dir.rglob("*.rsp"),
                *rsp_dir.rglob("*.rsp2"),
            ]
        ),
        "response",
        use_header=True,
    )

    paired = [
        detector
        for detector in DETECTORS
        if detector in npy_map and detector in rsp_map
    ]

    if not paired:
        raise RuntimeError(
            "No detector has both an NPY file and a response."
        )

    viewing_angles = None
    source_visible = None
    poshist_path = None
    selection_met = None
    source_ra = None
    source_dec = None

    if args.detectors:
        requested = [
            item.strip().lower()
            for item in args.detectors.split(",")
            if item.strip()
        ]
        invalid = sorted(
            set(requested) - set(DETECTORS)
        )

        if invalid:
            raise ValueError(
                f"Unknown detectors: {invalid}"
            )

        missing = [
            detector
            for detector in requested
            if detector not in paired
        ]

        if missing:
            raise RuntimeError(
                "Requested detectors without NPY/RSP pairs: "
                f"{missing}"
            )

        paired = requested

    elif not args.no_poshist_selection:
        poshist_path = poshist_path_from_ini(
            ini_values,
            ini,
        )

        reference_detector = paired[0]
        reference_payload = payload(
            npy_map[reference_detector]
        )

        source_ra = reference_payload.get(
            "RA",
            ini_ra,
        )
        source_dec = reference_payload.get(
            "DEC",
            ini_dec,
        )

        if source_ra is None or source_dec is None:
            raise KeyError(
                "RA/Dec were not found in either the "
                "NPY payload or INI."
            )

        selection_met = float(
            reference_payload["TRIGTIME"]
        )

        paired, viewing_angles, source_visible = (
            select_detectors_from_poshist(
                poshist_path=poshist_path,
                ra=float(source_ra),
                dec=float(source_dec),
                met=selection_met,
                available_detectors=paired,
                nai_max_angle=float(
                    args.nai_max_angle
                ),
                bgo_selection=args.bgo_selection,
            )
        )

    if not paired:
        raise RuntimeError(
            "No detectors remain after selection."
        )

    # Use the light-curve source interval defined by the simulation parameters.
    source_params_path = (
        Path(args.events_root).expanduser().resolve().parent.parent
        / "resources"
        / "sgrb_foreground_params.npz"
    )

    if not source_params_path.is_file():
        raise FileNotFoundError(
            f"Source-parameter file not found: {source_params_path}"
        )

    resource_id = (int(simulation_id) - 1) // 1000

    with np.load(source_params_path, allow_pickle=False) as source_params:
        matches = np.flatnonzero(
            np.asarray(source_params["id"], dtype=int) == resource_id
        )

        if matches.size != 1:
            raise RuntimeError(
                f"Expected exactly one source-parameter row for "
                f"SIM{simulation_id} (resource id={resource_id}); "
                f"found {matches.size}."
            )

        index = int(matches[0])

        simulation_source_start = float(
            source_params["lc_start"][index]
        )
        simulation_source_stop = float(
            source_params["lc_stop"][index]
        )

    (
        simulation_source_duration,
        simulation_background_flank,
        simulation_support_duration,
        simulation_background_start,
        simulation_background_stop,
    ) = dynamic_background_window(
        simulation_source_start,
        simulation_source_stop,
    )

    print(
        f"\n{'=' * 72}\n"
        f"Simulation {simulation_id}\n"
        f"{'=' * 72}"
    )
    print(f"INI:       {ini}")
    print(f"Responses: {rsp_dir}")
    print(f"Photons:   {photon_dir}")
    print(f"Output:    {output}")
    print(f"Detectors: {', '.join(paired)}")

    if args.no_background:
        print("Background: disabled")
    else:
        print(
            "Background: "
            f"{args.background_distribution}, "
            f"{simulation_background_start:.6f} to "
            f"{simulation_background_stop:.6f} s"
        )
        print(
            "Background rates: "
            f"NaI={args.nai_background_rate} counts/s, "
            f"BGO={args.bgo_background_rate} counts/s"
        )
        print(
            "Background spectrum: "
            f"{args.background_shape}; "
            f"minimum channel rate="
            f"{args.minimum_channel_rate} counts/s"
        )
        print(
            "Background sample period: "
            f"{args.background_sample_period} s"
        )
        print(f"Base background seed: {args.seed}")

    ini_copy = output.parent / ini.name
    copy_file(
        ini,
        ini_copy,
        args.overwrite,
    )

    results = []

    for detector in paired:
        print(f"\nConverting {detector}...")

        result = convert(
            simulation_id,
            detector,
            npy_map[detector],
            rsp_map[detector],
            output,
            ini_ra,
            ini_dec,
            simulation_background_start,
            simulation_background_stop,
            args,
        )
        results.append(result)

        check = result["validation"]

        print(
            f"  PASS: total={check['events']}, "
            f"source={check['source_events']}, "
            f"background={check['background_events']}, "
            f"before={check['events_before_source']}, "
            f"after={check['events_after_source']}, "
            f"channels={check['channels']}, "
            f"relative time={check['relative_time_range']}"
        )

    summary = {
        "simulation": f"SIM{simulation_id}",
        "ini": str(ini),
        "ini_values": ini_values,
        "output_directory": str(output),
        "paired_detectors": paired,
        "selection": {
            "mode": (
                "manual"
                if args.detectors
                else (
                    "all_paired"
                    if args.no_poshist_selection
                    else "poshist"
                )
            ),
            "poshist": (
                str(poshist_path)
                if poshist_path is not None
                else None
            ),
            "source_visible": source_visible,
            "selection_met": selection_met,
            "source_ra": (
                float(source_ra)
                if source_ra is not None
                else None
            ),
            "source_dec": (
                float(source_dec)
                if source_dec is not None
                else None
            ),
            "nai_max_angle": float(
                args.nai_max_angle
            ),
            "bgo_selection": args.bgo_selection,
            "detector_angles_deg": viewing_angles,
        },
        "npy_without_response": sorted(
            set(npy_map) - set(rsp_map)
        ),
        "response_without_npy": sorted(
            set(rsp_map) - set(npy_map)
        ),
        "source_timing": {
            "start": float(simulation_source_start),
            "stop": float(simulation_source_stop),
            "duration": float(simulation_source_duration),
        },
        "background_simulation": {
            "enabled": not args.no_background,
            "distribution": (
                None
                if args.no_background
                else args.background_distribution
            ),
            "flank_duration_each_side": (
                None
                if args.no_background
                else float(simulation_background_flank)
            ),
            "total_tte_support_duration": (
                None
                if args.no_background
                else float(simulation_support_duration)
            ),
            "start": (
                None
                if args.no_background
                else float(simulation_background_start)
            ),
            "stop": (
                None
                if args.no_background
                else float(simulation_background_stop)
            ),
            "nai_total_rate_counts_per_second": (
                None
                if args.no_background
                else float(args.nai_background_rate)
            ),
            "bgo_total_rate_counts_per_second": (
                None
                if args.no_background
                else float(args.bgo_background_rate)
            ),
            "minimum_channel_rate": (
                None
                if args.no_background
                else float(args.minimum_channel_rate)
            ),
            "sample_period": (
                None
                if args.no_background
                else float(
                    args.background_sample_period
                )
            ),
            "base_seed": (
                None
                if args.no_background
                else int(args.seed)
            ),
            "spectral_shape": args.background_shape,
            "nai_spectral_index": (
                None
                if args.no_background
                else float(
                    args.nai_background_index
                )
            ),
            "bgo_spectral_index": (
                None
                if args.no_background
                else float(
                    args.bgo_background_index
                )
            ),
            "time_profile": "constant",
        },
        "event_deadtime": float(args.event_deadtime),
        "overflow_deadtime": float(
            args.overflow_deadtime
        ),
        "gti_padding": float(args.gti_padding),
        "detectors": results,
    }

    summary_path = (
        output.parent
        / "tte_conversion_summary.json"
    )
    summary_path.write_text(
        json.dumps(
            json_safe(summary),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print(
        "\nAll selected detectors passed the "
        "GbmTte round-trip and binning tests."
    )
    print(
        f"Pipeline-ready data directory: {output}"
    )
    print(f"Summary: {summary_path}")

    return {
        "status": "completed",
        "simulation_id": simulation_id,
        "output": str(output),
        "summary": str(summary_path),
        "detectors": paired,
    }


def main() -> int:
    args = args_parser()
    validate_args(args)

    events_root = (
        args.events_root
        .expanduser()
        .resolve()
    )
    output_root = (
        args.output_root
        .expanduser()
        .resolve()
    )

    ini_dir = events_root / "ini"
    rsp_root = events_root / "drm"
    photon_root = events_root / "photon"

    for path, label in (
        (events_root, "events root"),
        (ini_dir, "INI directory"),
        (rsp_root, "response root"),
        (photon_root, "photon root"),
    ):
        if not path.is_dir():
            raise NotADirectoryError(
                f"{label} not found: {path}"
            )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    occulted_log = (
        args.occulted_log
        if args.occulted_log is not None
        else output_root
        / "earth_occulted_simulations.txt"
    )
    failed_log = (
        args.failed_log
        if args.failed_log is not None
        else output_root
        / "failed_simulations.txt"
    )
    completed_log = (
        args.completed_log
        if args.completed_log is not None
        else output_root
        / "completed_simulations.txt"
    )

    occulted_log = (
        occulted_log.expanduser().resolve()
    )
    failed_log = (
        failed_log.expanduser().resolve()
    )
    completed_log = (
        completed_log.expanduser().resolve()
    )

    ini_files = sorted(
        ini_dir.glob(args.ini_pattern)
    )

    if args.ids:
        requested_ids = {
            item.strip()
            for item in args.ids.split(",")
            if item.strip()
        }
        ini_files = [
            path
            for path in ini_files
            if path.stem in requested_ids
        ]

        missing_ids = sorted(
            requested_ids
            - {path.stem for path in ini_files}
        )

        if missing_ids:
            print(
                "Warning: requested IDs without matching "
                f"INI files: {missing_ids}"
            )

    if args.limit is not None:
        ini_files = ini_files[: args.limit]

    if not ini_files:
        raise FileNotFoundError(
            f"No INI files matched {args.ini_pattern!r} "
            f"in {ini_dir}"
        )

    print("GBM simulation folder conversion")
    print(f"Events root: {events_root}")
    print(f"Output root: {output_root}")
    print(f"INI files:   {len(ini_files)}")
    print(f"Occulted log: {occulted_log}")
    print(f"Failure log:  {failed_log}")
    print(f"Completed log: {completed_log}")

    batch_results = []
    completed = 0
    occulted = 0
    failed = 0
    skipped_existing = 0

    for index, ini in enumerate(
        ini_files,
        start=1,
    ):
        simulation_id = simulation_id_from_ini(
            ini
        )
        rsp_dir = (
            rsp_root
            / f"auto_sim{simulation_id}"
        )
        photon_dir = (
            photon_root
            / f"ph_{simulation_id}"
        )
        output = output_directory(
            output_root,
            simulation_id,
            args.output_suffix,
        )
        summary_path = (
            output.parent
            / "tte_conversion_summary.json"
        )

        print(
            f"\n[{index}/{len(ini_files)}] "
            f"SIM{simulation_id}"
        )

        if (
            summary_path.exists()
            and not args.overwrite
        ):
            print(
                "Skipping existing converted simulation: "
                f"{summary_path}"
            )
            skipped_existing += 1
            batch_results.append(
                {
                    "simulation_id": simulation_id,
                    "status": "existing",
                    "summary": str(summary_path),
                }
            )
            continue

        try:
            result = convert_one_simulation(
                simulation_id=simulation_id,
                ini=ini.resolve(),
                rsp_dir=rsp_dir.resolve(),
                photon_dir=photon_dir.resolve(),
                output=output.resolve(),
                args=args,
            )

        except EarthOccultedError as exc:
            reference_met = "unknown"
            reference_ra = "unknown"
            reference_dec = "unknown"

            try:
                npy_files = sorted(
                    photon_dir.rglob("*.npy")
                )

                if npy_files:
                    reference = payload(npy_files[0])
                    reference_met = (
                        f"{float(reference['TRIGTIME']):.6f}"
                    )
                    reference_ra = (
                        f"{float(reference.get('RA')):.6f}"
                        if reference.get("RA") is not None
                        else "unknown"
                    )
                    reference_dec = (
                        f"{float(reference.get('DEC')):.6f}"
                        if reference.get("DEC") is not None
                        else "unknown"
                    )
            except Exception:
                pass

            line = (
                f"SIM{simulation_id}\t"
                f"MET={reference_met}\t"
                f"RA={reference_ra}\t"
                f"DEC={reference_dec}\t"
                f"{exc}"
            )
            append_unique_log(
                occulted_log,
                simulation_id,
                line,
            )
            print(
                f"Skipping SIM{simulation_id}: {exc}"
            )
            print(
                "Recorded occulted simulation in: "
                f"{occulted_log}"
            )

            occulted += 1
            batch_results.append(
                {
                    "simulation_id": simulation_id,
                    "status": "earth_occulted",
                    "reason": str(exc),
                }
            )
            continue

        except KeyboardInterrupt:
            raise

        except Exception as exc:
            line = (
                f"SIM{simulation_id}\t"
                f"{type(exc).__name__}\t"
                f"{exc}"
            )
            append_unique_log(
                failed_log,
                simulation_id,
                line,
            )
            print(
                f"FAILED SIM{simulation_id}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            failed += 1
            batch_results.append(
                {
                    "simulation_id": simulation_id,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "reason": str(exc),
                }
            )
            continue

        append_unique_log(
            completed_log,
            simulation_id,
            (
                f"SIM{simulation_id}\t"
                f"{result['output']}"
            ),
        )
        completed += 1
        batch_results.append(result)

    batch_summary = {
        "events_root": str(events_root),
        "output_root": str(output_root),
        "requested_ini_pattern": args.ini_pattern,
        "total_ini_files": len(ini_files),
        "completed": completed,
        "earth_occulted": occulted,
        "failed": failed,
        "skipped_existing": skipped_existing,
        "results": batch_results,
    }

    batch_summary_path = (
        output_root
        / "batch_conversion_summary.json"
    )
    batch_summary_path.write_text(
        json.dumps(
            json_safe(batch_summary),
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )

    print("\nBatch conversion finished.")
    print(f"Completed:        {completed}")
    print(f"Earth-occulted:   {occulted}")
    print(f"Failed:           {failed}")
    print(
        f"Skipped existing: {skipped_existing}"
    )
    print(
        f"Batch summary:    {batch_summary_path}"
    )

    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nConversion interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(
            f"ERROR: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise