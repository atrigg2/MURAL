"""Adapt Fermi GBM detector products to MURAL's generic detector model."""

from collections.abc import Iterable

from ...detectors import DetectorSpec
from .inventory import GbmDetectorFiles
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
        nai_energy_range (tuple[float, float]): Analysis range applied to GBM
            NaI detectors.
        bgo_energy_range (tuple[float, float]): Analysis range applied to GBM
            BGO detectors.

    Returns:
        list[DetectorSpec]: Ordered generic detector specifications.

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
            )
        )

    return specs
