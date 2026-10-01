"""Configure and apply preprocessing to Fermi GBM TTE data.

This module loads or interactively defines detector, energy, and time-window
settings; identifies available NaI and BGO TTE files; slices source and
background data; and returns the prepared products used by later analyses.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Any

from gdt.missions.fermi.gbm.tte import GbmTte

import re

from .config_loader import (
    load_burst_defaults,
    save_burst_defaults,
    burst_defaults_config_path,
)
from .detectors import DetectorSpec, PreparedDetector
from .missions.fermi_gbm.adapter import build_detector_specs
from .missions.fermi_gbm.inventory import inventory_detectors


@dataclass
class PreprocessConfig:

    """Preprocessing settings for one burst dataset.

    Attributes:
        burst_dir (pathlib.Path): Directory containing the burst TTE files.
        use_bgo (bool): Whether available BGO data should be included.
        nai_emin (float): NaI lower energy bound in keV.
        nai_emax (float): NaI upper energy bound in keV.
        bgo_emin (float): BGO lower energy bound in keV.
        bgo_emax (float): BGO upper energy bound in keV.
        src_t0 (float): Source-window start in seconds relative to trigger.
        src_t1 (float): Source-window stop in seconds relative to trigger.
        bkg_t0 (float): Background-window start in seconds relative to trigger.
        bkg_t1 (float): Background-window stop in seconds relative to trigger.
    """

    burst_dir: Path

    # Detector usage
    use_bgo: bool

    # Energy cuts (keV)
    nai_emin: float
    nai_emax: float
    bgo_emin: float
    bgo_emax: float

    # Time windows (seconds relative to trigger)
    src_t0: float
    src_t1: float
    bkg_t0: float
    bkg_t1: float


@dataclass
class PreprocessResult:

    """Prepared TTE products passed to downstream analyses.

    Attributes:
        config (PreprocessConfig): Preprocessing settings used for the burst.
        detector_specs (list[DetectorSpec]): Ordered generic detector
            specifications corresponding to the detector data used by this
            preprocessing run.
        prepared_detectors (list[PreparedDetector]): Opened and sliced
            detector products retained for downstream analyses.
        merged_tte: Source-sliced NaI and optional BGO TTE data merged into one
            event stream.
        nai_backgrounds (list): Background-sliced NaI TTE objects, retained
            separately by detector.
        bgo_background: Background-sliced BGO TTE object, or ``None`` when BGO
            data are disabled or unavailable.
    """

    config: PreprocessConfig
    detector_specs: List[DetectorSpec]
    prepared_detectors: List[PreparedDetector]
    merged_tte: Any                 # merged source-sliced TTE
    nai_backgrounds: List[Any]      # NaI background-sliced TTEs (kept separate)
    bgo_background: Optional[Any]   # BGO background-sliced TTE (kept separate, if present)


def _prompt_float(prompt: str, default: float) -> float:

    """Prompt for a floating-point value with a default.

    Args:
        prompt (str): Text displayed to the user.
        default (float): Value returned when the user submits an empty input.

    Returns:
        float: The entered value or the supplied default.

    Raises:
        ValueError: If the entered text cannot be converted to ``float``.
    """

    raw = input(f"{prompt} [{default}]: ").strip()
    if raw == "":
        return float(default)
    return float(raw)


def _prompt_yes_no(prompt: str, default: bool) -> bool:

    """Prompt for a yes-or-no response with a default.

    Args:
        prompt (str): Text displayed to the user.
        default (bool): Value returned when the user submits an empty input.

    Returns:
        bool: Parsed user response or the supplied default.
    """

    default_text = "yes" if default else "no"

    while True:
        raw = input(f"{prompt} [{default_text}]: ").strip().lower()

        if raw == "":
            return bool(default)

        if raw in ("y", "yes", "true", "1"):
            return True

        if raw in ("n", "no", "false", "0"):
            return False

        print("Please enter yes or no.")


def _get_default(config, keys, fallback):

    """Retrieve a nested configuration value with a fallback.

    Args:
        config (dict): Configuration mapping to search.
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


def _find_detector_files(burst_dir: Path):

    """Find NaI and BGO TTE files in a burst directory.

    Args:
        burst_dir (pathlib.Path): Directory containing downloaded GBM files.

    Returns:
        tuple[list[pathlib.Path], list[pathlib.Path]]: Sorted NaI and BGO TTE
            file paths.
    """

    files = sorted(burst_dir.glob("*"))

    nai_files = []
    bgo_files = []

    # Looks for _tte_n0_, _tte_na_, _tte_nb_, _tte_b0_, _tte_b1_
    det_re = re.compile(r"_tte_(n[0-9]|na|nb|b0|b1)_", re.IGNORECASE)

    for f in files:
        m = det_re.search(f.name)
        if not m:
            continue

        det = m.group(1).lower()

        if det in ("b0", "b1"):
            bgo_files.append(f)
        else:
            nai_files.append(f)

    return nai_files, bgo_files


def configure_preprocess_defaults(burst_dir):

    """Interactively configure and persist preprocessing settings.

    Args:
        burst_dir (str or pathlib.Path): Directory associated with the burst
            defaults configuration.

    Returns:
        PreprocessConfig | None: Validated preprocessing settings, or ``None``
            when numeric input or energy bounds are invalid.
    """

    burst_dir = Path(burst_dir)

    defaults = load_burst_defaults(burst_dir)

    if defaults is None:
        print("No burst defaults YAML found; using first-run prompt values.")
        defaults = {}
    else:
        print(f"Loaded burst defaults: {burst_defaults_config_path(burst_dir)}")

    print("\nPreprocess inputs (press Enter to accept defaults)")
    try:
        use_bgo = _prompt_yes_no(
            "Use BGO data",
            _get_default(defaults, ["preprocess", "use_bgo"], True),
        )

        nai_emin = _prompt_float(
            "NaI Emin (keV)",
            _get_default(defaults, ["preprocess", "nai", "emin"], 8.0),
        )
        nai_emax = _prompt_float(
            "NaI Emax (keV)",
            _get_default(defaults, ["preprocess", "nai", "emax"], 900.0),
        )

        if use_bgo:
            bgo_emin = _prompt_float(
                "BGO Emin (keV)",
                _get_default(defaults, ["preprocess", "bgo", "emin"], 200.0),
            )
            bgo_emax = _prompt_float(
                "BGO Emax (keV)",
                _get_default(defaults, ["preprocess", "bgo", "emax"], 40000.0),
            )
        else:
            bgo_emin = _get_default(defaults, ["preprocess", "bgo", "emin"], 200.0)
            bgo_emax = _get_default(defaults, ["preprocess", "bgo", "emax"], 40000.0)
            print("BGO data disabled; BGO energy range prompts skipped.")

        src_t0 = _prompt_float(
            "Source window start (s)",
            _get_default(defaults, ["preprocess", "source_window", "start"], -5.0),
        )
        src_t1 = _prompt_float(
            "Source window end (s)",
            _get_default(defaults, ["preprocess", "source_window", "stop"], 50.0),
        )
        bkg_t0 = _prompt_float(
            "Background window start (s)",
            _get_default(defaults, ["preprocess", "background_window", "start"], -200.0),
        )
        bkg_t1 = _prompt_float(
            "Background window end (s)",
            _get_default(defaults, ["preprocess", "background_window", "stop"], 50.0),
        )
    except ValueError:
        print("Error: please enter numbers only for these fields.")
        return None

    if nai_emax <= nai_emin:
        print("Error: NaI Emax must be greater than NaI Emin.")
        return None

    if use_bgo and bgo_emax <= bgo_emin:
        print("Error: BGO Emax must be greater than BGO Emin when BGO is enabled.")
        return None

    cfg = PreprocessConfig(
        burst_dir=burst_dir,
        use_bgo=use_bgo,
        nai_emin=nai_emin, nai_emax=nai_emax,
        bgo_emin=bgo_emin, bgo_emax=bgo_emax,
        src_t0=src_t0, src_t1=src_t1,
        bkg_t0=bkg_t0, bkg_t1=bkg_t1,
    )

    # Preserve unrelated YAML sections while replacing only the accepted
    # preprocessing settings for this burst.
    accepted_defaults = defaults

    accepted_defaults["preprocess"] = {
        "use_bgo": bool(cfg.use_bgo),
        "nai": {"emin": cfg.nai_emin, "emax": cfg.nai_emax},
        "bgo": {"emin": cfg.bgo_emin, "emax": cfg.bgo_emax},
        "source_window": {"start": cfg.src_t0, "stop": cfg.src_t1},
        "background_window": {"start": cfg.bkg_t0, "stop": cfg.bkg_t1},
    }

    save_burst_defaults(cfg.burst_dir, accepted_defaults)
    print(f"Saved burst defaults: {burst_defaults_config_path(cfg.burst_dir)}")

    return cfg


def load_preprocess_config(burst_dir):

    """Load saved preprocessing settings for a burst.

    Args:
        burst_dir (str or pathlib.Path): Directory associated with the burst
            defaults configuration.

    Returns:
        PreprocessConfig | None: Saved preprocessing settings, or the result of
            interactive configuration when no saved preprocess section exists.
    """

    burst_dir = Path(burst_dir)

    defaults = load_burst_defaults(burst_dir)

    if defaults is None or "preprocess" not in defaults:
        return configure_preprocess_defaults(burst_dir)

    print(f"Loaded burst defaults: {burst_defaults_config_path(burst_dir)}")
    print("Using saved preprocess inputs from burst defaults YAML.")

    cfg = PreprocessConfig(
        burst_dir=burst_dir,
        use_bgo=bool(_get_default(defaults, ["preprocess", "use_bgo"], True)),
        nai_emin=_get_default(defaults, ["preprocess", "nai", "emin"], 8.0),
        nai_emax=_get_default(defaults, ["preprocess", "nai", "emax"], 900.0),
        bgo_emin=_get_default(defaults, ["preprocess", "bgo", "emin"], 200.0),
        bgo_emax=_get_default(defaults, ["preprocess", "bgo", "emax"], 40000.0),
        src_t0=_get_default(defaults, ["preprocess", "source_window", "start"], -5.0),
        src_t1=_get_default(defaults, ["preprocess", "source_window", "stop"], 50.0),
        bkg_t0=_get_default(defaults, ["preprocess", "background_window", "start"], -200.0),
        bkg_t1=_get_default(defaults, ["preprocess", "background_window", "stop"], 50.0),
    )

    return cfg


def run(burst_dir):

    """Preprocess one burst dataset for downstream analysis.

    Args:
        burst_dir (str or pathlib.Path): Directory containing the burst TTE
            files and associated defaults configuration.

    Returns:
        PreprocessResult | None: Merged source TTE data, detector-specific
            background data, and the effective configuration, or ``None`` when
            configuration or required NaI data are unavailable.
    """

    burst_dir = Path(burst_dir)

    if not burst_dir.exists():
        print(f"Error: burst_dir not found: {burst_dir}")
        return None

    cfg = load_preprocess_config(burst_dir)

    if cfg is None:
        return None

    # ---- Find detector files that were downloaded ----
    n_detect, b_detect = _find_detector_files(cfg.burst_dir)

    if not n_detect:
        print(f"Error: No NaI TTE files found in {cfg.burst_dir}")
        print("Tip: we may need to adjust the filename matching in preprocess._find_detector_files().")
        return None

    print(f"\nFound {len(n_detect)} NaI TTE files.")

    if cfg.use_bgo:
        if b_detect:
            print(f"Found {len(b_detect)} BGO TTE file(s).")
        else:
            print("Found 0 BGO TTE files (continuing without BGO).")
    else:
        print("BGO data disabled by preprocess configuration.")
        b_detect = []

    # Build the new generic detector representation in the exact detector
    # order used by the existing GBM preprocessing path. Downstream modules
    # continue using the legacy NaI/BGO products until they are migrated.
    inventory = inventory_detectors(cfg.burst_dir)

    detector_by_tte_path = {
        files.tte_path.resolve(): detector
        for detector, files in inventory.items()
    }

    selected_tte_paths = list(n_detect)

    if cfg.use_bgo and b_detect:
        selected_tte_paths.append(b_detect[0])

    detector_order = []

    for path in selected_tte_paths:
        detector = detector_by_tte_path.get(path.resolve())

        if detector is None:
            raise RuntimeError(
                "GBM detector inventory could not identify TTE file: "
                f"{path}"
            )

        detector_order.append(detector)

    detector_specs = build_detector_specs(
        inventory,
        detector_order,
        nai_energy_range=(cfg.nai_emin, cfg.nai_emax),
        bgo_energy_range=(cfg.bgo_emin, cfg.bgo_emax),
    )

    # Prepare every selected detector through the same common workflow.
    # Mission-specific behavior has already been reduced to the DetectorSpec
    # produced by the GBM adapter.
    prepared_detectors = []
    merge = []

    for spec in detector_specs:
        tte = GbmTte.open(str(spec.tte_path))

        # Background retains the full detector energy range so downstream
        # background fitting can apply the detector's configured range.
        background_tte = tte.slice_time(
            [cfg.bkg_t0, cfg.bkg_t1]
        )

        # Source data receive the detector-specific energy selection as early
        # as possible, followed by the common source time selection.
        source_tte = (
            tte.slice_energy(spec.energy_range)
               .slice_time([cfg.src_t0, cfg.src_t1])
        )

        prepared_detectors.append(
            PreparedDetector(
                spec=spec,
                tte=tte,
                source_tte=source_tte,
                background_tte=background_tte,
            )
        )

        merge.append(source_tte)

    # Preserve the existing PreprocessResult compatibility fields while
    # downstream consumers are migrated to prepared_detectors.
    nai_backgrounds = [
        detector.background_tte
        for detector in prepared_detectors
        if detector.spec.background_group == "nai"
    ]

    bgo_backgrounds = [
        detector.background_tte
        for detector in prepared_detectors
        if detector.spec.background_group == "bgo"
    ]

    if len(bgo_backgrounds) > 1:
        raise RuntimeError(
            "Fermi GBM preprocessing currently supports at most one "
            "selected BGO detector."
        )

    bgo_bkgd = bgo_backgrounds[0] if bgo_backgrounds else None

    # Use GDT's full uniqueness check so overlapping detector time ranges do not
    # cause valid source events to be masked during the merged event stream.
    tte_merge = GbmTte.merge(merge, force_unique=True)

    print("Preprocess complete: source slices prepared and merged.")
    return PreprocessResult(
        config=cfg,
        detector_specs=detector_specs,
        prepared_detectors=prepared_detectors,
        merged_tte=tte_merge,
        nai_backgrounds=nai_backgrounds,
        bgo_background=bgo_bkgd,
    )
