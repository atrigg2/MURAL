"""Adapt Fermi GBM detector products to MURAL's generic detector model."""

from collections.abc import Iterable
from pathlib import Path

from gdt.missions.fermi.gbm.tte import GbmTte

from ...detectors import DetectorSpec
from .inventory import GbmDetectorFiles, inventory_detectors
from .settings import (
    DEFAULT_BGO_ENERGY_RANGE,
    DEFAULT_NAI_ENERGY_RANGE,
    background_group_for_detector,
    energy_range_for_detector,
)


def build_detector_specs(
    inventory: dict[str, GbmDetectorFiles],
    detector_order: Iterable[str],
    nai_energy_range=DEFAULT_NAI_ENERGY_RANGE,
    bgo_energy_range=DEFAULT_BGO_ENERGY_RANGE,
) -> list[DetectorSpec]:

    """Build ordered generic detector specifications from GBM products.

    The supplied detector order is preserved exactly. Detector selection is
    expected to have been performed before calling this function.

    Args:
        inventory (dict[str, GbmDetectorFiles]): Inventoried GBM detector
            products keyed by detector name.
        detector_order (Iterable[str]): Detector identifiers in the order they
            should be used by downstream analyses.
        nai_energy_range (tuple[float, float], optional): NaI energy range
            in keV. Default is (8.0, 900.0).
        bgo_energy_range (tuple[float, float], optional): BGO energy range
            in keV. Default is (200.0, 40000.0).

    Returns:
        (list): Ordered :class:`~mural.detectors.DetectorSpec` objects.
            Only NaI detectors are enabled for timing.

    Raises:
        ValueError: If the detector order contains a duplicate or an unknown
            GBM detector identifier.
        RuntimeError: If a selected detector has no inventoried TTE data.
    """

    specs = []
    seen = set()

    for detector_name in detector_order:
        detector = str(detector_name).strip().lower()

        if detector in seen:
            raise ValueError(
                f"Duplicate detector in Fermi GBM selection: {detector}"
            )

        seen.add(detector)

        files = inventory.get(detector)

        if files is None:
            raise RuntimeError(
                "Selected Fermi GBM detector is missing from the data "
                f"inventory: {detector}"
            )

        energy_range = energy_range_for_detector(
            detector,
            nai_energy_range=nai_energy_range,
            bgo_energy_range=bgo_energy_range,
        )

        specs.append(
            DetectorSpec(
                name=detector,
                mission="fermi",
                instrument="gbm",
                tte_path=files.tte_path,
                response_path=files.response_path,
                energy_range=energy_range,
                background_group=background_group_for_detector(detector),
                use_for_timing=(background_group_for_detector(detector) == "nai"),
            )
        )

    return specs


def open_detector_tte(spec: DetectorSpec):
    """Open the event data for a Fermi GBM detector.

    Args:
        spec (:class:`~mural.detectors.DetectorSpec`): Detector specification.

    Returns:
        (:class:`~gdt.missions.fermi.gbm.tte.GbmTte`): Opened TTE data.

    Raises:
        ValueError: If the specification is not for Fermi GBM.
    """
    if (spec.mission, spec.instrument) != ("fermi", "gbm"):
        raise ValueError(f"Not a Fermi GBM detector: {spec.mission}/{spec.instrument}")
    return GbmTte.open(str(spec.tte_path))


def merge_detector_sources(source_ttes):
    """Merge selected detector source event lists using GDT.

    Args:
        source_ttes (list): Source-window GbmTte objects.

    Returns:
        (:class:`~gdt.missions.fermi.gbm.tte.GbmTte`): Merged event data.

    Note:
        GDT is called with ``force_unique=True``. The merged product is not
        a substitute for detector-resolved exposure calculations.
    """
    return GbmTte.merge(source_ttes, force_unique=True)


def event_time_from_met(burst_dir, event_met):
    """Convert Fermi MET to trigger-relative time, verifying TTE coverage.

    Args:
        burst_dir (str or pathlib.Path): Burst-data directory.
        event_met (float): Fermi mission elapsed time in seconds.

    Returns:
        (float): Event time in seconds relative to the trigger of a covering
            detector TTE file.

    Raises:
        ValueError: If no inventoried TTE file covers the event time.
    """
    burst_dir = Path(burst_dir)
    event_met = float(event_met)
    inventory = inventory_detectors(burst_dir)
    if not inventory:
        raise ValueError(f"No GBM TTE files found for MET conversion in {burst_dir}")

    checked_ranges = []
    for detector, files in inventory.items():
        tte = GbmTte.open(str(files.tte_path))
        try:
            if tte.trigtime is None:
                continue
            event_t0 = event_met - float(tte.trigtime)
            tstart, tstop = tte.time_range
            checked_ranges.append((detector, float(tstart), float(tstop)))
            if tstart <= event_t0 <= tstop:
                return event_t0
        finally:
            tte.close()
    raise ValueError(
        f"Event MET {event_met} is outside GBM TTE coverage in {burst_dir}; "
        f"checked={checked_ranges}"
    )


def open_spectral_collections(specs):
    """Open selected GBM TTE and response files in detector order.

    Args:
        specs (iterable): Detector specifications in the required order.

    Returns:
        (tuple): Detector names, GDT TTE collection, and GDT response
            collection, in that order.

    Raises:
        RuntimeError: If no detectors are selected or a response is missing.
        ValueError: If detectors are duplicated, incompatible, or a response
            type is unsupported.
    """
    from gdt.missions.fermi.gbm.collection import GbmDetectorCollection
    from gdt.missions.fermi.gbm.response import GbmRsp, GbmRsp2

    specs = list(specs)
    if not specs:
        raise RuntimeError("No selected detectors for spectral analysis")
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate selected spectral detectors")
    ttes, responses = [], []
    for spec in specs:
        if (spec.mission, spec.instrument) != ("fermi", "gbm"):
            raise ValueError(f"Not a Fermi GBM detector: {spec.name}")
        if spec.response_path is None:
            raise RuntimeError(f"Selected detector {spec.name} has no response")
        path = Path(spec.response_path)
        filename = path.name.lower()
        if "_ctime_" in filename:
            raise ValueError(f"CTIME response is unsuitable for TTE fitting: {path}")
        ttes.append(open_detector_tte(spec))
        if filename.endswith(".rsp2"):
            responses.append(GbmRsp2.open(str(path)))
        elif filename.endswith(".rsp"):
            responses.append(GbmRsp.open(str(path)))
        else:
            raise ValueError(f"Unsupported response file type: {path}")
    return (names,
            GbmDetectorCollection.from_list(ttes, names=names),
            GbmDetectorCollection.from_list(responses, names=names))


def build_spectral_fit_products(specs, ttes, responses, *, src_range,
                                background_range, event_t0, bin_rate):
    """Prepare PHA spectra and detector response matrices using GDT.

    Args:
        specs (iterable): Ordered detector specifications.
        ttes (iterable): Opened TTE objects in detector order.
        responses (iterable): Opened response objects in detector order.
        src_range (tuple[float, float]): Spectral integration interval in seconds
            relative to the instrument trigger.
        background_range (tuple[float, float]): Outer preprocessing interval in
            seconds relative to the analysis event.
        event_t0 (float): Event time in seconds relative to the trigger.
        bin_rate (float): Time-bin width in seconds.

    Returns:
        (tuple[list, list]): GDT PHA spectra and response objects in detector
            order.

    Raises:
        ValueError: If detector and input collection lengths differ.
        RuntimeError: If a detector does not produce exactly one PHA.

    Note:
        Each detector uses its own energy range. For time-dependent RSP2
        responses, the response is extracted at event_t0. Responses are
        consumed as supplied; MURAL does not generate them.
    """
    from gdt.core.binning.unbinned import bin_by_time
    from gdt.missions.fermi.gbm.collection import GbmDetectorCollection

    specs = list(specs)
    ttes, responses = list(ttes), list(responses)
    phas, drms = [], []
    if len(specs) != len(ttes) or len(specs) != len(responses):
        raise ValueError("Spectral detector, TTE, and response counts differ")
    for spec, tte, response in zip(specs, ttes, responses):
        phaii = tte.slice_time([
            event_t0 + background_range[0],
            event_t0 + background_range[1],
        ]).to_phaii(bin_by_time, bin_rate, time_ref=0.0)
        # The collection dispatches the appropriate NaI/BGO GDT method.
        single = GbmDetectorCollection.from_list([phaii], names=[spec.name])
        spectrum = single.to_pha(
            time_ranges=src_range,
            nai_kwargs={"energy_range": tuple(spec.energy_range)},
            bgo_kwargs={"energy_range": tuple(spec.energy_range)},
        )
        if len(spectrum) != 1:
            raise RuntimeError(f"Expected one PHA for detector {spec.name}")
        phas.append(spectrum[0])
        if hasattr(response, "extract_drm"):
            drms.append(response.extract_drm(atime=event_t0))
        else:
            drms.append(response)
    return phas, drms


def nearby_local_trigger_directories(archive_root, event_met):
    """Bound fallback readout discovery to the event's nearby GBM UTC days.

    MET is seconds since 2001-01-01; the small leap-second/clock difference
    is safely covered by searching the preceding and following UTC dates.
    Filename proximity is *only* a discovery filter: each match must still
    pass ``event_time_from_met`` against actual TTE coverage.

    Args:
        archive_root (str or pathlib.Path): Root of the GBM trigger archive.
        event_met (float): Fermi mission elapsed time in seconds.

    Yields:
        (pathlib.Path): Candidate paths for the estimated date and adjacent days.
    """
    from datetime import datetime, timedelta, timezone

    anchor = datetime(2001, 1, 1, tzinfo=timezone.utc)
    estimate = anchor + timedelta(seconds=float(event_met))
    archive_root = Path(archive_root)
    for day_offset in (-1, 0, 1):
        stamp = (estimate + timedelta(days=day_offset)).strftime("%y%m%d")
        yield from sorted(archive_root.glob(f"bn{stamp}???"))
