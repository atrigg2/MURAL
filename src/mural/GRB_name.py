"""Prepare Fermi GBM burst data for downstream analysis.

This module resolves burst metadata and localization, selects appropriate GBM
detectors, downloads required TRIGDAT, TTE, and response files, and verifies
that each selected detector has the files needed by the analysis pipeline.
"""

from pathlib import Path

from gdt.missions.fermi.gbm.finders import TriggerFinder
from gdt.missions.fermi.gbm.catalogs import BurstCatalog, TriggerCatalog

from . import localize_trigger


NAME = 'grb'


class MissingDetectorFilesError(RuntimeError):

    """Raised when required files remain missing after download attempts."""

    def __init__(self, burst_name, burst_dir, selection_label, missing_files):

        """Initialize an error describing incomplete detector data.

        Args:
            burst_name (str): Burst identifier associated with the missing files.
            burst_dir (str or pathlib.Path): Local burst-data directory.
            selection_label (str): Description of the detector-selection method.
            missing_files (list[dict]): Missing detector/file-type records.
        """

        self.burst_name = burst_name
        self.burst_dir = Path(burst_dir)
        self.selection_label = selection_label
        self.missing_files = missing_files

        super().__init__(
            f"Missing detector files for {burst_name}: {missing_files}"
        )


def _get_trigger_catalog_localization(trigger_table):

    """Extract usable localization metadata from a Trigger Catalog table.

    Args:
        trigger_table (table): Catalog table containing RA, Dec, error radius, and
            localization-source columns.

    Returns:
        dict | None: Localization values in degrees, or ``None`` when the
        table is empty, incomplete, or contains unreadable or NaN coordinates.
    """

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

    """Normalize a detector list and apply the configured BGO preference.

    Args:
        selected_detectors (iterable): Detector identifiers selected for the burst.
        use_bgo (bool): Whether BGO detectors should remain in the selection.

    Returns:
        list[str]: Normalized detector identifiers with BGO detectors removed
        when ``use_bgo`` is false.
    """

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

    """Check whether a required GBM data product exists locally.

    Args:
        burst_dir (str or pathlib.Path): Directory containing burst data files.
        det_name (str, optional): Detector identifier, required for detector
            products. Default is None.
        file_type (str, optional): Product type to check: ``"tte"``, ``"rsp"``,
            ``"rsp2"``, ``"response"``, or ``"trigdat"``. Default is ``tte``.

    Returns:
        bool: ``True`` when a matching file is present.

    Raises:
        ValueError: If ``file_type`` is not supported.

    Note:
        All three response selectors accept either suitable RSP or RSP2
        files, excluding CTIME. This checks names, not FITS contents.
    """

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
                name.endswith((".rsp2", ".rsp"))
                and f"_{det_name}_" in name
                and "_ctime_" not in name
                and ("_cspec_" in name or "_tte_" in name)
            ):
                return True
        return False

    raise ValueError("file_type must be 'tte', 'rsp', 'rsp2', 'response', or 'trigdat'")


def download_response_file(trig_finder, burst_dir, det_name):

    """Download the best available detector response file.

    RSP2 is preferred because it can represent time-dependent detector
    responses. A standard RSP file is requested when no RSP2 file is
    available.

    Args:
        trig_finder (:class:`~gdt.missions.fermi.gbm.finders.TriggerFinder`):
            GDT trigger finder used to retrieve GBM data products.
        burst_dir (str or pathlib.Path): Destination burst-data directory.
        det_name (str): GBM detector identifier.

    Note:
        Download failures are reported; the caller must verify that a suitable
        response is present. This function does not generate responses.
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


def ensure_detector_files(
    trig_finder, burst_dir, selected_detectors, selection_label, source_data_dir=None,
):

    """Ensure that each selected detector has TTE and response files.

    Existing files are reused, while missing TTE and response products are
    downloaded when possible. This also repairs older burst directories that
    contain only part of the required detector data.

    Args:
        trig_finder (:class:`~gdt.missions.fermi.gbm.finders.TriggerFinder`):
            GDT trigger finder used to retrieve GBM data products.
        burst_dir (str or pathlib.Path): Local burst-data directory.
        selected_detectors (iterable): Detector identifiers required for the analysis.
        selection_label (str): Description of how the detectors were selected.
        source_data_dir (str or pathlib.Path, optional): Existing data
            directory to link products from. Default is None.

    Raises:
        RuntimeError: If no detectors were selected.
        MissingDetectorFilesError: If required files remain missing after all
            download attempts.
    """

    burst_dir = Path(burst_dir)

    selected_detectors = [
        str(det).strip().lower()
        for det in selected_detectors
        if str(det).strip() != ""
    ]

    # Remove duplicate detector names while preserving the original selection
    # order used for download messages and downstream processing.
    selected_detectors = list(dict.fromkeys(selected_detectors))

    if not selected_detectors:
        raise RuntimeError(f"No detectors selected from {selection_label}.")

    if source_data_dir is not None:
        _link_existing_trigger_data(
            source_data_dir, burst_dir, selected_detectors=selected_detectors
        )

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

        # Recheck the directory after each download attempt rather than assuming
        # the GDT retrieval call created the requested files successfully.
        has_tte = file_exists(burst_dir, det_name, "tte")
        has_response = file_exists(burst_dir, det_name, "response")

        if not has_tte or not has_response:
            missing_after_download.append({
                "detector": det_name,
                "has_tte": has_tte,
                "has_response": has_response,
            })

    # Report all unresolved detector products together so batch processing can
    # log one complete diagnostic instead of failing on the first missing file.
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


def _link_existing_trigger_data(
    source_dir,
    burst_dir,
    selected_detectors=None,
):
    """Link existing TRIGDAT and selected detector data into the destination.

    Args:
        source_dir (str or pathlib.Path): Existing trigger-data directory.
        burst_dir (str or pathlib.Path): Destination data directory.
        selected_detectors (iterable, optional): Selected detector names.
            Default is None (TRIGDAT only).

    Raises:
        FileNotFoundError: If the source directory does not exist.

    Note:
        Existing destinations are left unchanged. CTIME responses are excluded.
    """

    source_dir = Path(source_dir)
    burst_dir = Path(burst_dir)

    if not source_dir.is_dir():
        raise FileNotFoundError(
            f"Existing trigger-data directory not found: {source_dir}"
        )

    burst_dir.mkdir(parents=True, exist_ok=True)

    selected = {
        str(det).strip().lower()
        for det in (selected_detectors or [])
    }

    linked_count = 0

    for source_file in source_dir.iterdir():
        if not source_file.is_file():
            continue

        name = source_file.name.lower()

        is_trigdat = (
            "trigdat" in name
            and name.endswith(".fit")
        )

        is_selected_detector_file = (
            bool(selected)
            and (
                "_tte_" in name
                or name.endswith((".rsp", ".rsp2"))
            )
            and any(
                f"_{det}_" in name
                for det in selected
            )
        )

        if is_selected_detector_file and name.endswith((".rsp", ".rsp2")):
            is_selected_detector_file = (
                "_ctime_" not in name and
                ("_cspec_" in name or "_tte_" in name)
            )

        if not (is_trigdat or is_selected_detector_file):
            continue

        destination = burst_dir / source_file.name

        if destination.exists() or destination.is_symlink():
            continue

        destination.symlink_to(source_file.resolve())
        linked_count += 1

    print(
        f"Linked {linked_count} selected GBM file(s) from "
        f"{source_dir} into {burst_dir}."
    )


def run(
    user_input=None,
    localization_override=None,
    use_bgo=True,
    output_name=None,
    source_data_dir=None,
    localization_channels="standard",
    detector_override=None,
    event_t0=0.0,
    return_selection=False,
    output_root=None,
):

    """Prepare one GBM trigger using GDT catalogs, localization and finders.

    Args:
        user_input (str, optional): Nine-digit GBM trigger identifier. If None,
            prompt interactively. Default is None.
        localization_override (dict, optional): Source RA and Dec in degrees,
            with optional error_radius and localization_source. Default is None.
        use_bgo (bool, optional): Include BGO detectors. Default is True.
        output_name (str, optional): Output directory name. Defaults to GRB plus
            the nine-digit trigger identifier.
        source_data_dir (str or pathlib.Path, optional): Existing data directory
            from which selected products may be linked. Default is None.
        localization_channels (str, optional): DoL channel preset, ``standard``
            or ``low``. Default is ``standard``.
        detector_override (list or tuple, optional): Explicit GBM detector names.
            Takes precedence over geometric selection, subject to use_bgo.
            Default is None.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger for localization geometry. Default is 0.0.
        return_selection (bool, optional): Also return selected detector names
            as an ordered tuple. Default is False.
        output_root (str or pathlib.Path, optional): Parent directory of the burst
            output. Default is ``OUT_DIR``.

    Returns:
        (pathlib.Path or tuple or None): Prepared data directory, or a pair of
            the directory and selected detector tuple when return_selection
            is True. None is returned for unsuccessful preparation paths.

    Raises:
        MissingDetectorFilesError: If required detector files remain missing.
        ValueError: If an explicit detector override is invalid or empty after
            applying the BGO preference.
    """

    if user_input is None:
        user_input = input("Enter GRB name or trigger number: ").strip()
    else:
        user_input = str(user_input).strip()

    if not user_input.isdigit() or len(user_input) != 9:
        print('Error: input must be 9 digits.')
        return None

    grb_full_name = f'GRB{user_input}'
    GBM_id = f'bn{user_input}'

    if output_name is None:
        output_name = grb_full_name
    else:
        output_name = str(output_name).strip()

    print(f'GRB full name: {grb_full_name}')

    in_burst_catalog = False
    detectors = None
    trigger_catalog_localization = None

    # Prefer the Burst Catalog detector mask when available; otherwise fall
    # back to Trigger Catalog coordinates or TRIGDAT-based localization.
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

    base_dir = (Path(output_root).expanduser().resolve()
                if output_root is not None else Path("OUT_DIR"))
    base_dir.mkdir(parents=True, exist_ok=True)

    burst_dir = base_dir / output_name / 'data'
    burst_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using directory: {burst_dir.resolve()}")

    if source_data_dir is not None:
        _link_existing_trigger_data(
            source_data_dir,
            burst_dir,
        )

    if not file_exists(burst_dir, file_type="trigdat"):
        print("Downloading TRIGDAT file...")
        trig_finder.get_trigdat(burst_dir)
    else:
        print("TRIGDAT file already exists. Skipping.")

    # Explicit detector selection takes precedence over geometric selection.
    if detector_override is not None:
        valid_detectors = {
            'n0', 'n1', 'n2', 'n3', 'n4', 'n5',
            'n6', 'n7', 'n8', 'n9', 'na', 'nb', 'b0', 'b1',
        }

        if not isinstance(detector_override, (list, tuple)):
            raise ValueError(
                "detector_override must be a list of GBM detector names."
            )

        selected_detectors = [
            str(det).strip().lower()
            for det in detector_override
        ]

        if not selected_detectors or any(
            det not in valid_detectors for det in selected_detectors
        ):
            raise ValueError(
                f"Invalid GBM detector override: {detector_override}"
            )

        selected_detectors = list(dict.fromkeys(selected_detectors))
        selected_detectors = _apply_bgo_preference(
            selected_detectors,
            use_bgo,
        )
        if not selected_detectors:
            raise ValueError(
                "Explicit detector override has no detectors allowed by the "
                "configured BGO preference."
            )

        ensure_detector_files(
            trig_finder,
            burst_dir,
            selected_detectors,
            selection_label="explicit detector override",
            source_data_dir=source_data_dir,
        )

        return (
            (burst_dir, tuple(selected_detectors))
            if return_selection else burst_dir
        )

    # An explicit localization takes precedence over catalog values so batch
    # runs can use externally supplied coordinates for detector selection.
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
            event_t0=event_t0,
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
            source_data_dir=source_data_dir,
        )

        return (
            (burst_dir, tuple(selected_detectors))
            if return_selection else burst_dir
        )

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
                event_t0=event_t0,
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
                source_data_dir=source_data_dir,
            )

            return (
                (burst_dir, tuple(selected_detectors))
                if return_selection else burst_dir
            )

        # Use TRIGDAT localization only when no usable external or catalog
        # coordinates are available for detector selection.
        print('No catalog localization available.')
        print('Falling back to TRIGDAT localization with Bayesian Blocks-derived intervals...')

        loc_result = localize_trigger.run(
            trigger_directory=burst_dir,
            trigger_number=user_input,
            source_intervals=None,
            background_intervals=None,
            timescale=0.064,
            poly_order=1,
            channels_selection=localization_channels,
            event_t0=event_t0,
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
            source_data_dir=source_data_dir,
        )

        return (
            (burst_dir, tuple(selected_detectors))
            if return_selection else burst_dir
        )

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

    # The catalog mask identifies NaI participation; choose the BGO detector
    # associated with the half containing the larger number of selected NaIs.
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
        source_data_dir=source_data_dir,
    )

    return (
        (burst_dir, tuple(selected_detectors))
        if return_selection else burst_dir
    )


def run_for_trigger(
    trigger_name,
    localization_override=None,
    use_bgo=True,
    output_name=None,
    source_data_dir=None,
    localization_channels="standard",
    detector_override=None,
    event_t0=0.0,
    return_selection=False,
    output_root=None,
):

    """Prepare one GBM trigger without interactive input.
    Delegates to :func:`run` after removing an optional GRB prefix.

    Args:
        trigger_name (str): Nine-digit trigger identifier, optionally prefixed
            with GRB.
        localization_override (dict, optional): Source RA and Dec in degrees,
            with optional error_radius and localization_source. Default is None.
        use_bgo (bool, optional): Include BGO detectors. Default is True.
        output_name (str, optional): Output directory name. Defaults to GRB plus
            the nine-digit trigger identifier.
        source_data_dir (str or pathlib.Path, optional): Existing data directory
            from which selected products may be linked. Default is None.
        localization_channels (str, optional): DoL channel preset, ``standard``
            or ``low``. Default is ``standard``.
        detector_override (list or tuple, optional): Explicit GBM detector names.
            Takes precedence over geometric selection, subject to use_bgo.
            Default is None.
        event_t0 (float, optional): Event time in seconds relative to the GBM
            trigger for localization geometry. Default is 0.0.
        return_selection (bool, optional): Also return selected detector names
            as an ordered tuple. Default is False.
        output_root (str or pathlib.Path, optional): Parent directory of the burst
            output. Default is ``OUT_DIR``.

    Returns:
        (pathlib.Path or tuple or None): Prepared data directory, or a pair of
            the directory and selected detector tuple when return_selection
            is True. None is returned for unsuccessful preparation paths.

    Raises:
        MissingDetectorFilesError: If required detector files remain missing.
        ValueError: If an explicit detector override is invalid or empty after
            applying the BGO preference.
    """

    trigger_name = str(trigger_name).strip()

    if trigger_name.startswith("GRB"):
        trigger_name = trigger_name[3:]

    return run(
        trigger_name,
        localization_override=localization_override,
        use_bgo=use_bgo,
        output_name=output_name,
        source_data_dir=source_data_dir,
        localization_channels=localization_channels,
        detector_override=detector_override,
        event_t0=event_t0,
        return_selection=return_selection,
        output_root=output_root,
    )
