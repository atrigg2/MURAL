from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Any

# If you use gdt for TTE:
from gdt.core.data_primitives import TimeEnergyBins  # optional typing, safe if available
from gdt.missions.fermi.gbm.tte import GbmTte


@dataclass
class PreprocessConfig:
    burst_dir: Path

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
    config: PreprocessConfig
    merged_tte: Any                 # merged source-sliced TTE
    nai_backgrounds: List[Any]      # NaI background-sliced TTEs (kept separate)
    bgo_background: Optional[Any]   # BGO background-sliced TTE (kept separate, if present)


def _prompt_float(prompt: str, default: float) -> float:
    raw = input(f"{prompt} [{default}]: ").strip()
    if raw == "":
        return float(default)
    return float(raw)


import re
from pathlib import Path

def _find_detector_files(burst_dir: Path):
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


def run(burst_dir):
    burst_dir = Path(burst_dir)

    if not burst_dir.exists():
        print(f"Error: burst_dir not found: {burst_dir}")
        return None

    print("\nPreprocess inputs (press Enter to accept defaults)")
    try:
        nai_emin = _prompt_float("NaI Emin (keV)", 8.0)
        nai_emax = _prompt_float("NaI Emax (keV)", 900.0)
        bgo_emin = _prompt_float("BGO Emin (keV)", 200.0)
        bgo_emax = _prompt_float("BGO Emax (keV)", 40000.0)

        src_t0 = _prompt_float("Source window start (s)", -5.0)
        src_t1 = _prompt_float("Source window end (s)", 50.0)
        bkg_t0 = _prompt_float("Background window start (s)", -200.0)
        bkg_t1 = _prompt_float("Background window end (s)", -50.0)
    except ValueError:
        print("Error: please enter numbers only for these fields.")
        return None

    cfg = PreprocessConfig(
        burst_dir=burst_dir,
        nai_emin=nai_emin, nai_emax=nai_emax,
        bgo_emin=bgo_emin, bgo_emax=bgo_emax,
        src_t0=src_t0, src_t1=src_t1,
        bkg_t0=bkg_t0, bkg_t1=bkg_t1,
    )

    # ---- Find detector files that were downloaded ----
    n_detect, b_detect = _find_detector_files(cfg.burst_dir)

    if not n_detect:
        print(f"Error: No NaI TTE files found in {cfg.burst_dir}")
        print("Tip: we may need to adjust the filename matching in preprocess._find_detector_files().")
        return None

    print(f"\nFound {len(n_detect)} NaI TTE files.")
    if b_detect:
        print(f"Found {len(b_detect)} BGO TTE file(s).")
    else:
        print("Found 0 BGO TTE files (continuing without BGO).")

    # ---- Apply time/energy slices, store backgrounds separately, merge source data ----
    bkgd_list = []      # NaI backgrounds kept separate
    merge = []          # source-only TTEs to merge
    bgo_bkgd = None     # BGO background kept separate

    # NaI loop
    for f in n_detect:
        tte = GbmTte.open(str(f))

        # background slice
        bkgd = tte.slice_time([cfg.bkg_t0, cfg.bkg_t1])
        bkgd_list.append(bkgd)

        # source slice (time + energy)
        tte_src = (
            tte.slice_energy((cfg.nai_emin, cfg.nai_emax))
               .slice_time([cfg.src_t0, cfg.src_t1])
        )
        merge.append(tte_src)

    # Optional BGO
    if b_detect:
        tte_b = GbmTte.open(str(b_detect[0]))

        # background slice stored separately
        bgo_bkgd = tte_b.slice_time([cfg.bkg_t0, cfg.bkg_t1])

        # source slice appended for merging
        tte_b_src = (
            tte_b.slice_energy((cfg.bgo_emin, cfg.bgo_emax))
                 .slice_time([cfg.src_t0, cfg.src_t1])
        )
        merge.append(tte_b_src)

    # Merge only source-sliced data
    tte_merge = GbmTte.merge(merge, force_unique=True)

    print("Preprocess complete: source slices prepared and merged.")
    return PreprocessResult(
        config=cfg,
        merged_tte=tte_merge,
        nai_backgrounds=bkgd_list,
        bgo_background=bgo_bkgd,
    )