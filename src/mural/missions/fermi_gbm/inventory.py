"""Inventory Fermi GBM detector data products."""

from dataclasses import dataclass
from pathlib import Path

import re


@dataclass(frozen=True)
class GbmDetectorFiles:

    """Paths associated with one inventoried GBM detector.

    Attributes:
        name (str): GBM detector identifier.
        tte_path (pathlib.Path): Detector TTE file.
        response_path (pathlib.Path | None): Matching RSP or RSP2 file when
            available.
    """

    name: str
    tte_path: Path
    response_path: Path | None


def inventory_detectors(burst_dir: Path) -> dict[str, GbmDetectorFiles]:
    """Inventory the newest TTE and the preferred suitable response per GBM detector.

    Time-dependent RSP2 is preferred to RSP; CTIME responses are never
    substituted for CSPEC/TTE spectral analysis. A response may be unavailable.

    Args:
        burst_dir (pathlib.Path): Directory containing local GBM files.

    Returns:
        (dict[str, GbmDetectorFiles]): Detector products keyed by detector
            name. Only detectors with TTE files are included.
    """
    burst_dir = Path(burst_dir)
    detector_re = re.compile(r"_(n[0-9]|na|nb|b0|b1)_", re.IGNORECASE)
    version_re = re.compile(r"_v(\d+)\.(?:fit|rsp2?)$", re.IGNORECASE)
    tte_map = {}
    response_map = {}

    for path in sorted(burst_dir.glob("*")):
        if not path.is_file():
            continue
        filename = path.name.lower()
        match = detector_re.search(filename)
        if match is None:
            continue
        detector = match.group(1).lower()
        version_match = version_re.search(filename)
        version = int(version_match.group(1)) if version_match else -1

        if "_tte_" in filename and filename.endswith(".fit"):
            rank = (version, filename)
            if detector not in tte_map or rank > tte_map[detector][0]:
                tte_map[detector] = (rank, path)
        elif filename.endswith((".rsp2", ".rsp")):
            if "_ctime_" in filename:
                continue
            if "_cspec_" not in filename and "_tte_" not in filename:
                continue
            rank = (int(filename.endswith(".rsp2")), version, filename)
            if detector not in response_map or rank > response_map[detector][0]:
                response_map[detector] = (rank, path)

    return {
        detector: GbmDetectorFiles(
            name=detector,
            tte_path=entry[1],
            response_path=(response_map[detector][1]
                           if detector in response_map else None),
        )
        for detector, entry in tte_map.items()
    }
