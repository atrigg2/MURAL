"""Define Fermi GBM detector settings used by MURAL."""

GBM_NAI_DETECTORS = (
    "n0",
    "n1",
    "n2",
    "n3",
    "n4",
    "n5",
    "n6",
    "n7",
    "n8",
    "n9",
    "na",
    "nb",
)

GBM_BGO_DETECTORS = (
    "b0",
    "b1",
)

DEFAULT_NAI_ENERGY_RANGE = (8.0, 900.0)
DEFAULT_BGO_ENERGY_RANGE = (200.0, 40000.0)


def energy_range_for_detector(
    detector_name,
    nai_energy_range=DEFAULT_NAI_ENERGY_RANGE,
    bgo_energy_range=DEFAULT_BGO_ENERGY_RANGE,
):

    """Return the configured energy range for one GBM detector.

    This function isolates the legacy NaI/BGO distinction inside the GBM
    mission layer. Generic MURAL analyses receive only the resulting
    detector-specific energy range.

    Args:
        detector_name (str): GBM detector identifier.
        nai_energy_range (tuple[float, float], optional): NaI energy range in
            keV. Default is (8.0, 900.0).
        bgo_energy_range (tuple[float, float], optional): BGO energy range in
            keV. Default is (200.0, 40000.0).

    Returns:
        (tuple[float, float]): Energy range in keV assigned to the detector.

    Raises:
        ValueError: If the detector identifier is not recognized as a GBM
            detector.
    """

    detector = str(detector_name).strip().lower()

    if detector in GBM_NAI_DETECTORS:
        return tuple(float(value) for value in nai_energy_range)

    if detector in GBM_BGO_DETECTORS:
        return tuple(float(value) for value in bgo_energy_range)

    raise ValueError(
        f"Unknown Fermi GBM detector: {detector_name}"
    )


def background_group_for_detector(detector_name):
    """Return the GBM background-fitting group for one detector.

    Args:
        detector_name (str): GBM detector identifier.

    Returns:
        (str): Background-fitting group identifier, ``nai`` or ``bgo``.

    Raises:
        ValueError: If the detector identifier is not recognized.
    """

    detector = str(detector_name).strip().lower()

    if detector in GBM_NAI_DETECTORS:
        return "nai"

    if detector in GBM_BGO_DETECTORS:
        return "bgo"

    raise ValueError(
        f"Unknown Fermi GBM detector: {detector_name}"
    )