"""Mission-independent detector data structures used by MURAL."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DetectorSpec:

    """Describe one selected detector before its data files are opened.

    Attributes:
        name (str): Mission-specific detector identifier.
        mission (str): Mission identifier, such as ``"fermi"``.
        instrument (str): Instrument identifier, such as ``"gbm"``.
        tte_path (pathlib.Path): Path to the detector event-data file.
        response_path (pathlib.Path | None): Path to the associated response
            file, or ``None`` when no response is available or required.
        energy_range (tuple[float, float]): Analysis energy range in keV.
        background_group (str): Identifier for the group whose detectors share
            a common selected polynomial order.
        use_for_timing (bool): Whether this detector contributes to the
            timing/duration event stream. Assigned by the mission adapter;
            default is True.
    """

    name: str
    mission: str
    instrument: str
    tte_path: Path
    response_path: Path | None
    energy_range: tuple[float, float]
    background_group: str
    use_for_timing: bool = True


@dataclass
class PreparedDetector:

    """Store one detector's opened and preprocessed data products.

    The original TTE object is retained so later analyses can derive products
    with analysis-specific binning without reopening the detector file.

    Attributes:
        spec (:class:`DetectorSpec`): Detector identity, file paths, and settings.
        tte (object): Opened detector TTE object.
        source_tte (object): Source-window TTE after the configured energy selection.
        background_tte (object): Background-window TTE retaining the full detector
            energy range for background-model fitting.
        response (object or None): Optional response object. Default is None.
    """

    spec: DetectorSpec
    tte: Any
    source_tte: Any
    background_tte: Any
    response: Any = None
