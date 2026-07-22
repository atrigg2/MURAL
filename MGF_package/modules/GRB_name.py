from pathlib import Path

from gdt.missions.fermi.gbm.finders import TriggerFinder
from gdt.missions.fermi.gbm.catalogs import BurstCatalog, TriggerCatalog

from modules import localize_trigger


NAME = 'grb'


class MissingDetectorFilesError(RuntimeError):
    def __init__(self, burst_name, burst_dir, selection_label, missing_files):
        self.burst_name = burst_name
        self.burst_dir = Path(burst_dir)
        self.selection_label = selection_label
        self.missing_files = missing_files

        super().__init__(
            f"Missing detector files for {burst_name}: {missing_files}"
        )


def _get_trigger_catalog_localization(trigger_table):
    if len(trigger_table) == 0:
        return None

    row = trigger_table[0]

    try:
        ra = float(row["RA"])
        dec = float(row["DEC"])
        error_radius = float(row["ERROR_RADIUS"])
        localization_source = str(row["LOCALIZATION_SOURCE"]).strip()
    except Exception as exc:
        print(f"Could not read Trigger Catalog localization columns: {exc}")
        return None

    if not all(value == value for value in [ra, dec, error_radius]):
        print("Trigger Catalog localization contains NaN values.")
        return None

    return {
        "ra": ra,
        "dec": dec,
        "error_radius": error_radius,
        "localization_source": localization_source,
    }


def _apply_bgo_preference(selected_detectors, use_bgo):
    selected_detectors = [
        str(det).strip().lower()
        for det in selected_detectors
        if str(det).strip() != ""
    ]

    if use_bgo:
        return selected_detectors

    filtered_detectors = [
        det
        for det in selected_detectors
        if det not in ("b0", "b1")
    ]

    print("BGO data disabled; excluding BGO from detector file preparation.")

    return filtered_detectors


def file_exists(burst_dir, det_name=None, file_type="tte"):
    burst_dir = Path(burst_dir)

    if file_type == "trigdat":
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if "trigdat" in name and name.endswith(".fit"):
                return True
        return False

    det_name = det_name.lower()

    if file_type == "tte":
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if "_tte_" in name and f"_{det_name}_" in name:
                return True
        return False

    if file_type in ("rsp", "rsp2", "response"):
        for f in burst_dir.iterdir():
            name = f.name.lower()
            if (
                (name.endswith(".rsp2") or name.endswith(".rsp"))
                and f"_{det_name}_" in name
            ):
                return True
        return False

    raise ValueError("file_type must be 'tte', 'rsp', 'rsp2', 'response', or 'trigdat'")


def download_response_file(trig_finder, burst_dir, det_name):
    """
    Try to download a response file for one detector.

    Prefer RSP2. If no RSP2 appears, fall back to RSP.
    """
    burst_dir = Path(burst_dir)
    det_name = det_name.lower()

    print(f"Downloading RSP2 for {det_name}...")

    try:
        trig_finder.get_rsp2(burst_dir, ctime=False, dets=det_name)
    except Exception as exc:
        print(f"Could not download RSP2 for {det_name}: {exc}")

    if file_exists(burst_dir, det_name, "response"):
        return

    print(f"No RSP2 found for {det_name}; trying RSP...")

    if not hasattr(trig_finder, "get_rsp"):
        print("This TriggerFinder does not provide get_rsp().")
        return

    try:
        trig_finder.get_rsp(burst_dir, ctime=False, dets=det_name)
    except TypeError:
        try:
            trig_finder.get_rsp(burst_dir, dets=det_name)
        except Exception as exc:
            print(f"Could not download RSP for {det_name}: {exc}")
    except Exception as exc:
        print(f"Could not download RSP for {det_name}: {exc}")


def ensure_detector_files(trig_finder, burst_dir, selected_detectors, selection_label):
    """
    Ensure every selected detector has both TTE and response files.

    This also repairs old burst folders that may contain TTE files but
    are missing the matching RSP/RSP2 files.
    """
    burst_dir = Path(burst_dir)

    selected_detectors = [
        str(det).strip().lower()
        for det in selected_detectors
        if str(det).strip() != ""
    ]

    selected_detectors = list(dict.fromkeys(selected_detectors))

    if not selected_detectors:
        raise RuntimeError(f"No detectors selected from {selection_label}.")

    missing_after_download = []

    print(f"\nEnsuring TTE/response files for {selection_label} detector selection...")

    for det_name in selected_detectors:
        print(f"Detector {det_name} selected from {selection_label}.")

        if not file_exists(burst_dir, det_name, "tte"):
            print(f"Downloading TTE for {det_name}...")
            try:
                trig_finder.get_tte(burst_dir, dets=det_name)
            except Exception as exc:
                print(f"Could not download TTE for {det_name}: {exc}")
        else:
            print(f"TTE for {det_name} already exists. Skipping.")

        if not file_exists(burst_dir, det_name, "response"):
            download_response_file(trig_finder, burst_dir, det_name)
        else:
            print(f"Response file for {det_name} already exists. Skipping.")

        has_tte = file_exists(burst_dir, det_name, "tte")
        has_response = file_exists(burst_dir, det_name, "response")

        if not has_tte or not has_response:
            missing_after_download.append({
                "detector": det_name,
                "has_tte": has_tte,
                "has_response": has_response,
            })

    if missing_after_download:
        burst_name = burst_dir.parent.name
        missing_files = []

        print("\nMissing detector files after attempted download:")
        for item in missing_after_download:
            detector = item["detector"]
            has_tte = item["has_tte"]
            has_response = item["has_response"]

            print(
                f" {detector}: "
                f"TTE={has_tte} response={has_response}"
            )

            if not has_tte:
                print(f"File not found: TTE for detector {detector}")
                missing_files.append({
                    "detector": detector,
                    "file_type": "tte",
                })

            if not has_response:
                print(f"File not found: response for detector {detector}")
                missing_files.append({
                    "detector": detector,
                    "file_type": "response",
                })

        raise MissingDetectorFilesError(
            burst_name=burst_name,
            burst_dir=burst_dir,
            selection_label=selection_label,
            missing_files=missing_files,
        )


def run(user_input=None, localization_override=None, use_bgo=True):
    if user_input is None:
        user_input = input("Enter GRB name or trigger number: ").strip()
    else:
        user_input = str(user_input).strip()

    if not user_input.isdigit() or len(user_input) != 9:
        print('Error: input must be 9 digits.')
        return None

    grb_full_name = f'GRB{user_input}'
    GBM_id = f'bn{user_input}'

    print(f'GRB full name: {grb_full_name}')

    in_burst_catalog = False
    detectors = None
    trigger_catalog_localization = None

    try:
        burstcat = BurstCatalog()
        burst = burstcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
        burst_table = burst.get_table(columns=['BCAT_DETECTOR_MASK'])

        if len(burst_table) > 0:
            detectors = str(burst_table['BCAT_DETECTOR_MASK'][0])
            in_burst_catalog = True
            print(f'Found GRB in Burst Catalog: {burst}')

    except Exception as e:
        print(f'Burst Catalog lookup failed or event was not found there: {e}')

    if not in_burst_catalog:
        try:
            trigcat = TriggerCatalog()
            trigger = trigcat.slice('trigger_name', lo=GBM_id, hi=GBM_id)
            trigger_table = trigger.get_table(
                columns=[
                    'TRIGGER_NAME',
                    'RA',
                    'DEC',
                    'ERROR_RADIUS',
                    'LOCALIZATION_SOURCE',
                ]
            )

            if len(trigger_table) == 0:
                print(f'Error: {GBM_id} was not found in the GBM Trigger Catalog.')
                return None

            trigger_catalog_localization = _get_trigger_catalog_localization(
                trigger_table
            )

            print(f'Found non-GRB or non-burst-catalog trigger in Trigger Catalog: {trigger}')

            if localization_override is not None:
                if trigger_catalog_localization is not None:
                    print('Trigger Catalog localization is available, but input RA/Dec override will be used.')
                else:
                    print('No usable Trigger Catalog localization found; input RA/Dec override will be used.')

            elif trigger_catalog_localization is not None:
                print('Using Trigger Catalog localization for detector selection:')
                print(f" RA:     {trigger_catalog_localization['ra']:.3f} deg")
                print(f" Dec:    {trigger_catalog_localization['dec']:.3f} deg")
                print(f" Err:    {trigger_catalog_localization['error_radius']:.3f} deg")
                print(f" Source: {trigger_catalog_localization['localization_source']}")

            else:
                print('No usable Trigger Catalog localization found.')
                print('This event will require TRIGDAT localization before detector selection.')

        except Exception as e:
            print(f'Error retrieving trigger from Trigger Catalog: {e}')
            return None

    try:
        trig_finder = TriggerFinder(user_input)
    except Exception as e:
        print(f'Error accessing HEASARC trigger data directory for {GBM_id}: {e}')
        return None

    base_dir = Path("OUT_DIR")
    base_dir.mkdir(exist_ok=True)

    burst_dir = base_dir / grb_full_name / 'data'
    burst_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using directory: {burst_dir.resolve()}")

    if not file_exists(burst_dir, file_type="trigdat"):
        print("Downloading TRIGDAT file...")
        trig_finder.get_trigdat(burst_dir)
    else:
        print("TRIGDAT file already exists. Skipping.")

    if localization_override is not None:
        print('\nUsing input RA/Dec localization override for detector selection.')

        loc_result = localize_trigger.select_detectors_from_radec(
            trigger_directory=burst_dir,
            ra=localization_override["ra"],
            dec=localization_override["dec"],
            error_radius=localization_override.get("error_radius"),
            localization_source=localization_override.get(
                "localization_source",
                "input RA/Dec override",
            ),
        )

        selected_detectors = loc_result['selected_detectors']['all_selected']
        selected_detectors = _apply_bgo_preference(
            selected_detectors,
            use_bgo,
        )

        ensure_detector_files(
            trig_finder,
            burst_dir,
            selected_detectors,
            selection_label="input RA/Dec override",
        )

        return burst_dir

    if not in_burst_catalog:
        print('\nThis trigger is not in the GBM Burst Catalog.')

        if trigger_catalog_localization is not None:
            print('Using Trigger Catalog localization for detector selection.')

            loc_result = localize_trigger.select_detectors_from_radec(
                trigger_directory=burst_dir,
                ra=trigger_catalog_localization["ra"],
                dec=trigger_catalog_localization["dec"],
                error_radius=trigger_catalog_localization["error_radius"],
                localization_source=(
                    "Trigger Catalog: "
                    f"{trigger_catalog_localization['localization_source']}"
                ),
            )

            selected_detectors = loc_result['selected_detectors']['all_selected']
            selected_detectors = _apply_bgo_preference(
                selected_detectors,
                use_bgo,
            )

            ensure_detector_files(
                trig_finder,
                burst_dir,
                selected_detectors,
                selection_label="Trigger Catalog localization",
            )

            return burst_dir

        print('No catalog localization available.')
        print('Falling back to TRIGDAT localization with Bayesian Blocks-derived intervals...')

        loc_result = localize_trigger.run(
            trigger_directory=burst_dir,
            trigger_number=user_input,
            source_intervals=None,
            background_intervals=None,
            timescale=0.064,
            poly_order=1,
            channels_selection='standard',
        )

        print('\nPreliminary localization complete.')

        selected_detectors = loc_result['selected_detectors']['all_selected']
        selected_detectors = _apply_bgo_preference(
            selected_detectors,
            use_bgo,
        )

        ensure_detector_files(
            trig_finder,
            burst_dir,
            selected_detectors,
            selection_label="TRIGDAT localization fallback",
        )

        return burst_dir

    nai_names = [
        'n0', 'n1', 'n2', 'n3', 'n4', 'n5',
        'n6', 'n7', 'n8', 'n9', 'na', 'nb',
    ]

    if detectors is None or len(detectors) < len(nai_names):
        print(f"Error: invalid Burst Catalog detector mask: {detectors}")
        return None

    selected_detectors = []

    for i, det_name in enumerate(nai_names):
        if detectors[i] == '1':
            print(f"Detector {det_name} was involved in the GRB analysis.")
            selected_detectors.append(det_name)

    if use_bgo:
        bgo_1 = sum(float(x) for x in detectors[0:6])
        bgo_2 = sum(float(x) for x in detectors[6:12])

        bgo_det = "b0" if bgo_1 >= bgo_2 else "b1"

        print(f"Selected BGO detector: {bgo_det}")
        selected_detectors.append(bgo_det)
    else:
        print("BGO data disabled; no BGO detector will be prepared.")

    ensure_detector_files(
        trig_finder,
        burst_dir,
        selected_detectors,
        selection_label="Burst Catalog detector mask",
    )

    return burst_dir


def run_for_trigger(
    trigger_name,
    localization_override=None,
    use_bgo=True,
):
    """
    Batch-mode entry point.

    This lets main.py prepare one burst from a CSV row without prompting
    the user for a trigger number.
    """
    trigger_name = str(trigger_name).strip()

    if trigger_name.startswith("GRB"):
        trigger_name = trigger_name[3:]

    return run(
        trigger_name,
        localization_override=localization_override,
        use_bgo=use_bgo,
    )