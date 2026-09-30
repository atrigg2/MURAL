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


def inventory_detectors(
    burst_dir: Path,
) -> dict[str, GbmDetectorFiles]:

    """Inventory GBM detector TTE files and matching response files.

    Detectors with TTE data are included even when no response file is
    available. Analyses that require a response can enforce that requirement
    later.

    Args:
        burst_dir (pathlib.Path): Directory containing GBM burst data products.

    Returns:
        dict[str, GbmDetectorFiles]: Mapping from detector name to inventoried
            detector files.
    """

    burst_dir = Path(burst_dir)

    files = sorted(burst_dir.glob("*"))
    tte_map = {}
    response_map = {}

    detector_re = re.compile(
        r"_(n[0-9]|na|nb|b0|b1)_",
        re.IGNORECASE,
    )

    for path in files:
        match = detector_re.search(path.name)

        if match is None:
            continue

        detector = match.group(1).lower()
        filename = path.name.lower()

        if "_tte_" in filename:
            tte_map[detector] = path
        elif filename.endswith(".rsp2") or filename.endswith(".rsp"):
            response_map[detector] = path

    return {
        detector: GbmDetectorFiles(
            name=detector,
            tte_path=tte_path,
            response_path=response_map.get(detector),
        )
        for detector, tte_path in tte_map.items()
    }
