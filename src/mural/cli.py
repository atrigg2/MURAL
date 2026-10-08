"""Command-line entry point for the Fermi GBM burst analysis pipeline.

This module coordinates data acquisition, preprocessing, Bayesian-Blocks
analysis, background fitting, duration measurements, temporal tests,
spectral fitting, and light-curve generation for individual bursts or
CSV-defined batch runs.
"""

from pathlib import Path

import argparse
import traceback

import pandas as pd

from . import (
    GRB_name,
    data_redux,
    BB_analysis,
    bkgd_fit,
    t90_analysis,
    MGF_temp_test,
    spectral_fitting,
    lightcurve_plot,
)
from .batch_manifest import load_burst_manifest


ANALYSES = [
    ("Bayesian Blocks analysis", BB_analysis.run),
    ("Light curve plotting", None),
    ("Duration calculation", None),
    ("MGF temporal test", MGF_temp_test.run),
    ("Spectral fitting", None),
]

def parse_args():

    """Parse command-line options for single-burst and batch execution.

    Returns:
        argparse.Namespace: Parsed command-line arguments.
    """

    parser = argparse.ArgumentParser(
        description="Fermi GBM burst analysis pipeline"
    )

    parser.add_argument(
        "-f",
        "--file",
        dest="manifest_file",
        default=None,
        help="CSV file containing a batch list of bursts to analyze.",
    )

    parser.add_argument(
        "--data-dir",
        dest="local_data_dir",
        default=None,
        help=(
            "Use an existing local directory containing TTE and "
            "response files instead of downloading data."
        ),
    )

    return parser.parse_args()

def show_analysis_menu():

    """Display the interactive analysis menu for a single burst."""

    print("\nAnalysis options:")
    for i, (label, _) in enumerate(ANALYSES, start=1):
        print(f" {i}. {label}")
    print(" 0. Quit")

def show_batch_analysis_menu():

    """Display the analyses available for batch processing."""

    print("\nBatch analysis options:")
    print(" 1. Duration calculation")
    print(" 2. MGF temporal test")
    print(" 3. Time-integrated spectral fitting")
    print(" 4. Time-resolved spectral fitting")
    print(" 5. Light curve plotting")
    print(" 0. Done selecting analyses")


def choose_batch_analyses():

    """Prompt for and return the analyses selected for a batch run.

    Returns:
        list[str]: Unique analysis identifiers in selection order.
    """

    selected = []

    while True:
        if selected:
            print("\nCurrently selected batch analyses:")
            for analysis in selected:
                print(f" - {analysis}")

        show_batch_analysis_menu()
        choice = input("Choose a batch analysis option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "duration" not in selected:
                selected.append("duration")

        elif choice == "2":
            if "mgf_temp" not in selected:
                selected.append("mgf_temp")

        elif choice == "3":
            if "spectral_time_integrated" not in selected:
                selected.append("spectral_time_integrated")

        elif choice == "4":
            if "spectral_time_resolved" not in selected:
                selected.append("spectral_time_resolved")

        elif choice == "5":
            if "lightcurve" not in selected:
                selected.append("lightcurve")

        else:
            print("Invalid option.")

    return selected    

def show_spectral_model_menu():

    """Display the spectral models available for fitting."""

    print('\nSpectral fitting model options:')
    print(' 1. Best-fit model')
    print(' 2. Power-law')
    print(' 3. Comptonized')
    print(' 4. Band')
    print(' 5. Blackbody')
    print(' 6. Double Blackbody')
    print(' 0. Back')


def show_spectral_time_menu():

    """Display the available spectral-fitting time modes."""

    print('\nSpectral fitting options:')
    print(' 1. Time-integrated spectral fit')
    print(' 2. Time-resolved spectral fit')
    print(' 0. Back to main menu')


def show_time_resolved_interval_menu():

    """Display interval-selection options for time-resolved fitting."""

    print('\nTime-resolved interval options:')
    print(' 1. Bayesian Block intervals')
    print(' 2. User-defined intervals')
    print(' 0. Back to spectral fitting menu')


def show_spectral_stat_menu():

    """Display the fit statistics available for spectral analysis."""

    print('\nSpectral fitting statistic options:')
    print(' 1. cstat')
    print(' 2. pstat')
    print(' 3. pgstat')
    print(' 0. Back')


def show_user_interval_input_menu():

    """Display methods for defining custom time-resolved intervals."""

    print('\nUser-defined interval options:')
    print(' 1. Enter a bin size to divide T100')
    print(' 2. Manual bin edges')
    print(' 0. Back to interval menu')


def choose_user_defined_intervals():

    """Prompt for custom time intervals for time-resolved fitting.

    Returns:
        dict | None: Interval configuration using either a positive bin width
        or strictly increasing manual bin edges, or ``None`` if cancelled.
    """

    while True:
        show_user_interval_input_menu()
        choice = input('Choose a user-defined interval option: ').strip()

        if choice == '0':
            return None

        elif choice == '1':
            value = input(
                'Enter a bin size in seconds. '
                'T100 will be divided into consecutive intervals of this length, '
                'with any remainder used as the final interval: '
            ).strip()

            try:
                bin_width = float(value)
            except ValueError:
                print('Please enter a valid number.')
                continue

            if bin_width <= 0:
                print('Bin width must be positive.')
                continue

            return {
                'user_interval_mode': 'bin_width',
                'bin_width': bin_width,
            }

        elif choice == '2':
            value = input(
                'Enter comma-separated bin edges in seconds '
                '(example: -0.012, -0.004, 0.004, 0.012): '
            ).strip()

            try:
                edges = [float(x.strip()) for x in value.split(',') if x.strip() != '']
            except ValueError:
                print('Please enter only comma-separated numeric values.')
                continue

            if len(edges) < 2:
                print('You must provide at least two edges.')
                continue

            if any(edges[i] >= edges[i + 1] for i in range(len(edges) - 1)):
                print('Bin edges must be strictly increasing.')
                continue

            return {
                'user_interval_mode': 'manual_edges',
                'bin_edges': edges,
            }

        else:
            print('Invalid option.')


def choose_spectral_model():

    """Prompt for the spectral model to use in a fit.

    Returns:
        str | None: The selected model identifier, or ``None`` if cancelled.
    """

    while True:
        show_spectral_model_menu()
        choice = input('Choose a spectral model option: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'best_fit'
        elif choice == '2':
            return 'powerlaw'
        elif choice == '3':
            return 'comptonized'
        elif choice == '4':
            return 'band'
        elif choice == '5':
            return 'blackbody'
        elif choice == '6':
            return 'double_blackbody'
        else:
            print('Invalid option.')


def choose_spectral_statistic():

    """Prompt for the statistic to use in a spectral fit.

    Returns:
        str | None: The selected statistic identifier, or ``None`` if
        cancelled.
    """

    while True:
        show_spectral_stat_menu()
        choice = input('Choose a fitting statistic: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'cstat'
        elif choice == '2':
            return 'pstat'
        elif choice == '3':
            return 'pgstat'
        else:
            print('Invalid option.')


def choose_time_resolved_interval_mode():

    """Prompt for the interval source used in time-resolved fitting.

    Returns:
        str | None: ``"bb_intervals"`` or ``"user_intervals"``, or ``None``
        if the selection is cancelled.
    """

    while True:
        show_time_resolved_interval_menu()
        choice = input('Choose a time-resolved interval option: ').strip()

        if choice == '0':
            return None
        elif choice == '1':
            return 'bb_intervals'
        elif choice == '2':
            return 'user_intervals'
        else:
            print('Invalid option.')


def run_spectral_menu(session):

    """Run the interactive spectral-fitting workflow for one burst.

    Args:
        session (dict): Shared analysis state containing the prepared data
            and results from preceding pipeline stages.
    """

    while True:
        show_spectral_time_menu()
        time_choice = input('Choose a spectral fitting option: ').strip()

        if time_choice == '0':
            return

        elif time_choice == '1':
            mode = 'time_integrated'
            interval_mode = None
            interval_input = None

        elif time_choice == '2':
            mode = 'time_resolved'
            interval_mode = choose_time_resolved_interval_mode()
            if interval_mode is None:
                continue

            interval_input = None
            if interval_mode == 'user_intervals':
                interval_input = choose_user_defined_intervals()
                if interval_input is None:
                    continue

        else:
            print('Invalid option.')
            continue

        model = choose_spectral_model()
        if model is None:
            continue

        statistic = choose_spectral_statistic()
        if statistic is None:
            continue

        if mode == 'time_integrated':
            print('\nRunning time-integrated spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model=model,
                statistic=statistic,
            )
        else:
            print('\nRunning time-resolved spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_resolved',
                interval_mode=interval_mode,
                interval_input=interval_input,
                model=model,
                statistic=statistic,
            )
            

def show_lightcurve_menu():

    """Display the available light-curve plotting modes."""

    print('\nLight curve plotting options:')
    print(' 1. Light curve')
    print(' 2. Light curve + background')
    print(' 3. Light curve + background + Bayesian Blocks')
    print(' 0. Back to main menu')

def run_lightcurve_menu(session):

    """Run the interactive light-curve plotting workflow for one burst.

    Args:
        session (dict): Shared analysis state containing the prepared data,
            Bayesian-Blocks result, and background fit.
    """

    while True:
        show_lightcurve_menu()
        choice = input('Choose a light curve option: ').strip()

        if choice == '0':
            return
        
        elif choice == '1':
            print('\nPlotting light curve...')
            lightcurve_plot.run(session, mode='without_background')

        elif choice == '2':
            print('\nPlotting light curve with background...')
            lightcurve_plot.run(session, mode='with_background')

        elif choice == '3':
            print('\nPlotting light curve with background and Bayesian Blocks...')
            lightcurve_plot.run(session, mode='with_background_and_bb')

        else:
            print('Invalid option.')


def choose_batch_lightcurve_modes():

    """Prompt for and return the light-curve modes used in a batch run.

    Returns:
        list[str]: Unique plotting-mode identifiers in selection order.
    """

    selected = []

    while True:
        print("\nBatch light curve options:")
        print(" 1. Light curve")
        print(" 2. Light curve + background")
        print(" 3. Light curve + background + Bayesian Blocks")
        print(" 4. All light curve plots")
        print(" 0. Done selecting light curve options")

        if selected:
            print("Currently selected light curve modes:")
            for mode in selected:
                print(f" - {mode}")

        choice = input("Choose a light curve option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "without_background" not in selected:
                selected.append("without_background")

        elif choice == "2":
            if "with_background" not in selected:
                selected.append("with_background")

        elif choice == "3":
            if "with_background_and_bb" not in selected:
                selected.append("with_background_and_bb")

        elif choice == "4":
            selected = [
                "without_background",
                "with_background",
                "with_background_and_bb",
            ]
            break

        else:
            print("Invalid option.")

    return selected


def show_duration_menu():

    """Display the available burst-duration measurements."""

    print('\nDuration calculation options:')
    print(' 1. T50')
    print(' 2. T90')
    print(' 3. T100')
    print(' 0. Back to main menu')


def run_duration_menu(session):

    """Run the interactive duration-analysis workflow for one burst.

    Args:
        session (dict): Shared analysis state containing the prepared data,
            Bayesian-Blocks result, and background fit.
    """

    while True:
        show_duration_menu()
        choice = input('Choose a duration option: ').strip()

        if choice == '0':
            return
        
        elif choice == '1':
            print('\nCalculating T50...')
            session['duration_result'] = t90_analysis.run(session, mode='t50')

        elif choice == '2':
            print('\nCalculating T90...')
            session['duration_result'] = t90_analysis.run(session, mode='t90')

        elif choice == '3':
            print('\nCalculating T100...')
            session['duration_result'] = t90_analysis.run(session, mode='t100')

        else:
            print('Invalid option.')

def choose_batch_duration_modes():

    """Prompt for and return the duration modes used in a batch run.

    Returns:
        list[str]: Unique duration identifiers in selection order.
    """

    selected = []

    while True:
        print("\nBatch duration options:")
        print(" 1. T50")
        print(" 2. T90")
        print(" 3. T100")
        print(" 4. All durations")
        print(" 0. Done selecting duration options")

        if selected:
            print("Currently selected duration modes:")
            for mode in selected:
                print(f" - {mode}")

        choice = input("Choose a duration option: ").strip()

        if choice == "0":
            break

        elif choice == "1":
            if "t50" not in selected:
                selected.append("t50")

        elif choice == "2":
            if "t90" not in selected:
                selected.append("t90")

        elif choice == "3":
            if "t100" not in selected:
                selected.append("t100")

        elif choice == "4":
            selected = ["t50", "t90", "t100"]
            break

        else:
            print("Invalid option.")

    return selected        


def _add_spectral_result_to_batch_row(batch_row, prefix, spectral_result):

    """Add catalog-level spectral-fit results to one batch-output row.

    Detailed fit parameters, detector selections, and goodness-of-fit
    diagnostics are retained in the per-burst spectral configuration rather
    than duplicated in the aggregate batch-results CSV.

    Args:
        batch_row (dict): Mutable aggregate batch-results row.
        prefix (str): Column-name prefix identifying the spectral analysis mode.
        spectral_result: Spectral-fitting result object to summarize.
    """

    if spectral_result is None:
        return

    batch_row[f"{prefix}_completed"] = True
    batch_row[f"{prefix}_model"] = spectral_result.model_name
    batch_row[f"{prefix}_statistic"] = spectral_result.statistic_name

    if spectral_result.fitter is not None:
        batch_row[f"{prefix}_fit_statistic"] = spectral_result.fitter.statistic
        batch_row[f"{prefix}_dof"] = spectral_result.fitter.dof

    src_range = getattr(spectral_result, "src_range", None)

    if src_range is not None:
        batch_row[f"{prefix}_source_t0"] = src_range[0]
        batch_row[f"{prefix}_source_t1"] = src_range[1]

    gof = getattr(spectral_result, "gof", None)

    if gof is not None:
        batch_row[f"{prefix}_gof_method"] = gof.method
        batch_row[f"{prefix}_gof_p_value"] = gof.p_value

    # Retain the spectral-shape parameters used by the validation tooling
    # without expanding every model parameter into the aggregate CSV.
    parameters = getattr(spectral_result, "parameters", None)

    if parameters is not None:
        for parameter in parameters:
            name = parameter.get("name")

            if name == "index":
                batch_row[f"{prefix}_index_value"] = parameter.get("value")
            elif name == "Epeak":
                batch_row[f"{prefix}_epeak_value"] = parameter.get("value")

    fluence = getattr(spectral_result, "fluence", None)

    if fluence is not None:
        energy_range = fluence.get("energy_range")

        if energy_range is not None:
            batch_row[f"{prefix}_energy_range_0"] = energy_range[0]
            batch_row[f"{prefix}_energy_range_1"] = energy_range[1]

        batch_row[f"{prefix}_fluence_confidence_level"] = fluence.get(
            "confidence_level"
        )
        batch_row[f"{prefix}_photon_fluence"] = fluence.get(
            "photon_fluence"
        )
        batch_row[f"{prefix}_photon_fluence_err_minus"] = fluence.get(
            "photon_fluence_err_minus"
        )
        batch_row[f"{prefix}_photon_fluence_err_plus"] = fluence.get(
            "photon_fluence_err_plus"
        )
        batch_row[f"{prefix}_energy_fluence"] = fluence.get(
            "energy_fluence"
        )
        batch_row[f"{prefix}_energy_fluence_err_minus"] = fluence.get(
            "energy_fluence_err_minus"
        )
        batch_row[f"{prefix}_energy_fluence_err_plus"] = fluence.get(
            "energy_fluence_err_plus"
        )


def _batch_parent_trigger_candidates(manifest, row_index):

    """Return nearby triggered rows that could contain a catalog event.

    Untriggered magnetar events may occur either before or after the GBM
    trigger within the same TTE readout.  Therefore both the nearest previous
    and nearest following triggered catalog rows are returned as candidates.

    Args:
        manifest (pandas.DataFrame): Loaded catalog manifest.
        row_index: Index of the catalog event row.

    Returns:
        list[str]: Candidate nine-digit trigger names in nearest-neighbor order.

    """

    row = manifest.loc[row_index]

    if (
        "trigger_name" in row.index
        and not pd.isna(row["trigger_name"])
    ):
        trigger_name = str(row["trigger_name"]).strip()

        if trigger_name:
            return [trigger_name]

    if "trigger_name" not in manifest.columns:
        return []

    position = manifest.index.get_loc(row_index)
    candidates = []

    previous_rows = manifest.iloc[:position]

    previous_triggers = (
        previous_rows["trigger_name"]
        .dropna()
        .astype("string")
        .str.strip()
    )

    previous_triggers = previous_triggers[
        previous_triggers != ""
    ]

    if not previous_triggers.empty:
        candidates.append(str(previous_triggers.iloc[-1]))

    following_rows = manifest.iloc[position + 1:]

    following_triggers = (
        following_rows["trigger_name"]
        .dropna()
        .astype("string")
        .str.strip()
    )

    following_triggers = following_triggers[
        following_triggers != ""
    ]

    if not following_triggers.empty:
        following_trigger = str(following_triggers.iloc[0])

        if following_trigger not in candidates:
            candidates.append(following_trigger)

    return candidates


def _batch_burst_dir_from_trigger(trigger_name):

    """Return the expected local data directory for a trigger.

    Args:
        trigger_name: Nine-digit trigger identifier, optionally prefixed
            with ``"GRB"``.

    Returns:
        pathlib.Path: Path to the burst's local data directory.
    """

    trigger_text = str(trigger_name).strip()

    if trigger_text.upper().startswith("GRB"):
        trigger_text = trigger_text[3:]

    return Path("OUT_DIR") / f"GRB{trigger_text}" / "data"


def _batch_burst_dir_from_row(row):

    """Return the data directory for one batch-manifest row.

    If the row supplies ``data_dir``, use that existing local directory.
    Otherwise, return the standard trigger-based output directory.

    Args:
        row (pandas.Series): Batch-manifest row containing ``trigger_name``
            and optionally ``data_dir``.

    Returns:
        pathlib.Path: Resolved burst data directory.
    """

    if "data_dir" in row.index and not pd.isna(row["data_dir"]):
        return Path(row["data_dir"]).expanduser().resolve()

    return _batch_burst_dir_from_trigger(row["trigger_name"])


def _preprocess_config_to_yaml_section(cfg):

    """Convert preprocessing settings into the persisted YAML structure.

    Args:
        cfg: Preprocessing configuration containing detector usage, energy
            bounds, and source/background time windows.

    Returns:
        dict: YAML-serializable preprocessing settings.
    """

    return {
        "use_bgo": bool(cfg.use_bgo),
        "nai": {"emin": cfg.nai_emin, "emax": cfg.nai_emax},
        "bgo": {"emin": cfg.bgo_emin, "emax": cfg.bgo_emax},
        "source_window": {"start": cfg.src_t0, "stop": cfg.src_t1},
        "background_window": {"start": cfg.bkg_t0, "stop": cfg.bkg_t1},
    }


def _save_batch_preprocess_defaults(burst_dir, cfg):

    """Persist shared preprocessing settings for one batch burst.

    Args:
        burst_dir: Data directory for the burst.
        cfg: Preprocessing configuration to save in the burst defaults file.
    """

    burst_dir = Path(burst_dir).expanduser().resolve()

    defaults = data_redux.load_burst_defaults(burst_dir)

    if defaults is None:
        defaults = {}

    defaults["preprocess"] = _preprocess_config_to_yaml_section(cfg)

    data_redux.save_burst_defaults(burst_dir, defaults)

    print(
        "Saved batch preprocess defaults: "
        f"{data_redux.burst_defaults_config_path(burst_dir)}"
    )


def _write_batch_missing_files_log(error):

    """Append missing detector-file details to the batch error log.

    Args:
        error: Missing-detector-files exception containing the burst name,
            data directory, detector-selection source, and missing-file list.
    """

    output_dir = Path("OUT_DIR") / "batch_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "batch_missing_files.txt"

    with output_file.open("a") as f:
        f.write(f"Burst: {error.burst_name}\n")
        f.write(f"Data directory: {error.burst_dir}\n")
        f.write(f"Detector selection source: {error.selection_label}\n")
        f.write("Missing files:\n")

        for item in error.missing_files:
            detector = item.get("detector", "unknown")
            file_type = item.get("file_type", "unknown")
            f.write(f"  - detector {detector}: {file_type}\n")

        f.write("\n")

    print(f"Wrote missing-file log entry: {output_file}")


def _write_batch_analysis_error_log(trigger_name, analysis_name, exc):

    """Append an analysis failure and traceback to the batch error log.

    Args:
        trigger_name: Nine-digit trigger identifier, optionally prefixed
            with ``"GRB"``.
        analysis_name (str): Name of the analysis stage that failed.
        exc (Exception): Exception raised by the analysis.
    """

    output_dir = Path("OUT_DIR") / "batch_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "batch_analysis_errors.txt"

    with output_file.open("a") as f:
        f.write(f"Burst: GRB{str(trigger_name).strip().removeprefix('GRB')}\n")
        f.write(f"Analysis: {analysis_name}\n")
        f.write(f"Error type: {type(exc).__name__}\n")
        f.write(f"Error message: {exc}\n")
        f.write("Traceback:\n")
        f.write(traceback.format_exc())
        f.write("\n")

    print(f"Wrote batch analysis error log entry: {output_file}")

    
def _localization_override_from_batch_row(row):

    """Build a detector-selection localization from a manifest row.

    Args:
        row (pandas.Series): Batch-manifest row that may contain ``ra`` and
            ``dec`` values in degrees.

    Returns:
        dict | None: Localization metadata for detector selection, or ``None``
        when coordinates are missing or invalid.
    """

    if "ra" not in row.index or "dec" not in row.index:
        return None

    ra = row["ra"]
    dec = row["dec"]

    if pd.isna(ra) or pd.isna(dec):
        return None

    try:
        ra = float(ra)
        dec = float(dec)
    except ValueError:
        print("Invalid batch RA/Dec values; ignoring CSV localization override.")
        return None

    return {
        "ra": ra,
        "dec": dec,
        "error_radius": None,
        "localization_source": "batch CSV RA/Dec",
    }    


def run_batch_pipeline(
    manifest,
    selected_analyses,
    batch_options,
    batch_preprocess_config=None,
):

    """Run the configured analysis workflow for each burst in a manifest.

    Args:
        manifest (pandas.DataFrame): Batch manifest containing at least a
            ``trigger_name`` column and optional localization coordinates.
        selected_analyses (list[str]): Analysis identifiers to run for each
            successfully prepared burst.
        batch_options (dict): Per-analysis options such as duration modes,
            spectral settings, and light-curve modes.
        batch_preprocess_config: Shared preprocessing configuration applied
            to each burst, or ``None`` to use the existing burst defaults.
    """

    print("\nPreparing batch pipeline...")
    print(f"Number of bursts: {len(manifest)}")

    batch_rows = []    

    for row_index, row in manifest.iterrows():
        trigger_name = None

        if "trigger_name" in row.index and not pd.isna(row["trigger_name"]):
            trigger_name = str(row["trigger_name"]).strip()

        event_met = None
        if "event_met" in row.index and not pd.isna(row["event_met"]):
            event_met = float(row["event_met"])

        event_utc = None
        if "event_utc" in row.index and not pd.isna(row["event_utc"]):
            event_utc = str(row["event_utc"]).strip()

        # A catalog row is the fundamental event record.  The row index keeps
        # distinct events separate even when their rounded EventMET values are
        # identical or when several events share one GBM trigger/readout.
        catalog_event_id = f"catalog_{int(row_index):04d}"

        batch_row = {
            "catalog_event_id": catalog_event_id,
            "event_met": event_met,
            "event_utc": event_utc,
            "trigger_name": trigger_name,
        }

        if "saturated" in manifest.columns:
            batch_row["input_saturated"] = bool(row["saturated"])

        if "most_probable_source" in manifest.columns:
            batch_row["input_source"] = row["most_probable_source"]

        if "ra" in manifest.columns:
            batch_row["input_ra"] = row["ra"]

        if "dec" in manifest.columns:
            batch_row["input_dec"] = row["dec"]

        parent_trigger_candidates = _batch_parent_trigger_candidates(
            manifest,
            row_index,
        )

        if not parent_trigger_candidates:
            print(
                " No candidate parent GBM trigger could be identified; "
                "skipping this catalog event."
            )
            continue

        if trigger_name is not None:
            # A triggered catalog event always uses its own GBM trigger.
            parent_trigger_name = parent_trigger_candidates[0]

        else:
            # An untriggered event may lie either before or after the GBM
            # trigger.  Select the candidate whose real TTE coverage contains
            # the catalog EventMET.
            matching_parents = []

            for candidate_trigger in parent_trigger_candidates:
                candidate_data_dir = (
                    Path("/GBMdata/triggers")
                    / f"bn{candidate_trigger}"
                )

                if not candidate_data_dir.is_dir():
                    continue

                try:
                    candidate_event_t0 = data_redux.event_time_from_met(
                        candidate_data_dir,
                        event_met,
                    )
                except ValueError:
                    continue

                matching_parents.append(
                    (
                        candidate_trigger,
                        candidate_event_t0,
                    )
                )

            if not matching_parents:
                print(
                    " No nearby GBM trigger has TTE coverage for "
                    f"EventMET {event_met}; skipping this catalog event."
                )
                continue

            # If more than one candidate happens to cover the event, prefer
            # the trigger closest in time to the catalog EventMET.
            matching_parents.sort(
                key=lambda item: abs(item[1])
            )

            parent_trigger_name = matching_parents[0][0]

        batch_row["parent_trigger_name"] = parent_trigger_name

        # Prefer manifest coordinates when provided so detector selection uses
        # the batch-supplied localization instead of relying on catalog lookup.
        localization_override = _localization_override_from_batch_row(row)

        if localization_override is not None:
            batch_row["localization_source"] = localization_override["localization_source"]
            batch_row["localization_ra"] = localization_override["ra"]
            batch_row["localization_dec"] = localization_override["dec"]

        print("\nBatch event:")
        print(f" catalog_event_id: {catalog_event_id}")
        print(f" row_index: {row_index}")
        print(f" event_met: {event_met}")
        print(f" event_utc: {event_utc}")
        print(f" trigger_name: {trigger_name}")

        if "ra" in manifest.columns and "dec" in manifest.columns:
            print(f" input_ra: {row['ra']}")
            print(f" input_dec: {row['dec']}")

        if localization_override is not None:
            print(" using batch CSV RA/Dec for detector selection:")
            print(f"  ra: {localization_override['ra']}")
            print(f"  dec: {localization_override['dec']}")

        print(" requested analyses:")
        for analysis in selected_analyses:
            print(f"  - {analysis}")

        print(" requested options:")
        for key, value in batch_options.items():
            print(f"  - {key}: {value}")

        if "data_dir" in row.index and not pd.isna(row["data_dir"]):
            burst_dir = _batch_burst_dir_from_row(row)

            if not burst_dir.is_dir():
                print(f" Local data directory not found; skipping: {burst_dir}")
                continue

            print(f" Using existing local data: {burst_dir}")

        else:
            try:
                source_data_dir = (
                    Path("/GBMdata/triggers")
                    / f"bn{parent_trigger_name}"
                )

                burst_dir = GRB_name.run_for_trigger(
                    parent_trigger_name,
                    localization_override=localization_override,
                    use_bgo=(
                        batch_preprocess_config.use_bgo
                        if batch_preprocess_config is not None
                        else True
                    ),
                    output_name=catalog_event_id,
                    source_data_dir=source_data_dir,
                )
            except GRB_name.MissingDetectorFilesError as exc:
                _write_batch_missing_files_log(exc)
                print(" Missing detector files; skipping this burst.")
                continue

        if batch_preprocess_config is not None:
            _save_batch_preprocess_defaults(
                burst_dir,
                batch_preprocess_config,
            )

        print(f" prepared_burst_dir: {burst_dir}")

        if not burst_dir:
            print(" Could not prepare burst data; skipping this burst.")
            continue

        if trigger_name is not None:
            # Catalog events with their own GBM trigger use the normal
            # trigger-centered time coordinate.
            event_t0 = 0.0

        elif event_met is not None:
            # Untriggered catalog events share the preceding trigger's TTE
            # readout, so convert the catalog MET to trigger-relative time.
            try:
                event_t0 = data_redux.event_time_from_met(
                    burst_dir,
                    event_met,
                )
            except ValueError as exc:
                print(
                    " Could not place untriggered catalog event "
                    f"inside parent TTE data: {exc}"
                )
                continue

        else:
            print(
                " Catalog event has neither a trigger name nor EventMET; "
                "skipping."
            )
            continue

        batch_row["event_t0"] = event_t0

        print(f" parent_trigger_name: {parent_trigger_name}")
        print(f" analysis_event_t0: {event_t0:.6f} s")

        prep = data_redux.run(
            burst_dir,
            event_t0=event_t0,
        )

        if not prep:
            print(" Data reduction failed; skipping this burst.")
            continue

        # Keep prerequisite and optional analysis products in one shared state
        # so downstream modules receive the results produced by earlier stages.
        session = {
            "prep": prep,
            "bb_result": None,
            "bkgd_fit": None,
            "duration_result": None,
            "mgf_temp_result": None,
            "spectral_result": None,
        }

        # Establish the burst interval and background model before running any
        # optional analysis because duration, spectra, and plots depend on both.
        print("\nRunning Bayesian Blocks (batch pipeline step)...")
        session["bb_result"] = BB_analysis.run(session)
        if session["bb_result"] is None:
            print(" Bayesian Blocks failed; skipping this burst.")
            continue

        print("\nRunning background fitting (batch pipeline step)...")
        session["bkgd_fit"] = bkgd_fit.run(session)
        if session["bkgd_fit"] is None:
            print(" Background fitting failed; skipping this burst.")
            continue

        print(" Batch setup complete for this burst.")    

        if "duration" in selected_analyses:
            for duration_mode in batch_options.get("duration_modes", []):
                print(f"\nRunning batch duration calculation: {duration_mode}")
                session["duration_result"] = t90_analysis.run(
                    session,
                    mode=duration_mode,
                )

                duration_result = session["duration_result"]

                if duration_result is not None:
                    prefix = duration_result.mode
                    batch_row[f"{prefix}_duration"] = duration_result.duration
                    batch_row[f"{prefix}_duration_err"] = duration_result.duration_err
                    batch_row[f"{prefix}_t_lo"] = duration_result.t_lo
                    batch_row[f"{prefix}_t_hi"] = duration_result.t_hi

       
        if "mgf_temp" in selected_analyses:
            print("\nRunning batch MGF temporal test...")
            session["mgf_temp_result"] = MGF_temp_test.run(session)

            mgf_result = session["mgf_temp_result"]

            if mgf_result is not None:
                for key, value in vars(mgf_result).items():
                    if isinstance(value, (str, int, float, bool)):
                        batch_row[f"mgf_{key}"] = value


        if "spectral_time_integrated" in selected_analyses:
            spectral_options = batch_options["spectral_time_integrated"]

            print("\nRunning batch time-integrated spectral fitting...")
            session["spectral_result"] = spectral_fitting.run(
                session,
                mode="time_integrated",
                model=spectral_options["model"],
                statistic=spectral_options["statistic"],
            )

            spectral_result = session["spectral_result"]

            if spectral_result is not None:
                _add_spectral_result_to_batch_row(
                    batch_row,
                    "time_integrated",
                    spectral_result,
                )

        if "spectral_time_resolved" in selected_analyses:
            spectral_options = batch_options["spectral_time_resolved"]

            print("\nRunning batch time-resolved spectral fitting...")
            session["spectral_result"] = spectral_fitting.run(
                session,
                mode="time_resolved",
                interval_mode=spectral_options["interval_mode"],
                interval_input=spectral_options["interval_input"],
                model=spectral_options["model"],
                statistic=spectral_options["statistic"],
            )

            spectral_result = session["spectral_result"]

            if spectral_result is not None:
                batch_row["time_resolved_model"] = spectral_options["model"]
                batch_row["time_resolved_statistic"] = spectral_options["statistic"]
                batch_row["time_resolved_interval_mode"] = spectral_options["interval_mode"]
                batch_row["time_resolved_completed"] = True                

        if "lightcurve" in selected_analyses:
            for lightcurve_mode in batch_options.get("lightcurve_modes", []):
                print(f"\nRunning batch light curve plot: {lightcurve_mode}")

                # Plot generation is non-critical to the scientific results, so
                # record failures without discarding the burst's completed analyses.
                try:
                    lightcurve_plot.run(
                        session,
                        mode=lightcurve_mode,
                    )
                except Exception as exc:
                    print(
                        " Light curve plot failed; logging the error "
                        "and continuing the batch."
                    )
                    print(f" Error: {type(exc).__name__}: {exc}")

                    _write_batch_analysis_error_log(
                        trigger_name,
                        f"lightcurve_{lightcurve_mode}",
                        exc,
                    )

                    batch_row[f"lightcurve_{lightcurve_mode}_created"] = False
                    batch_row[f"lightcurve_{lightcurve_mode}_error"] = str(exc)
                    continue

                batch_row[f"lightcurve_{lightcurve_mode}_created"] = True       

        batch_rows.append(batch_row)           

    # Result dictionaries may contain different analysis-specific fields;
    # DataFrame construction forms their column union and leaves unused values missing.
    results = pd.DataFrame(batch_rows)

    print("\nBatch results:")
    print(results)

    output_dir = Path("OUT_DIR") / "batch_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "batch_results.csv"
    results.to_csv(output_file, index=False)

    print(f"\nSaved batch results: {output_file}")                     

def main():

    """Run the command-line interface for batch or single-burst analysis.

    Returns:
        int: Process exit status; zero for normal completion and nonzero when
        setup or a required pipeline stage fails.
    """

    args = parse_args()

    if args.manifest_file is not None:
        manifest = load_burst_manifest(args.manifest_file)

        print("Loaded batch burst manifest:")
        print(manifest)
        print(manifest.dtypes)

        first_burst_dir = (
            Path("OUT_DIR")
            / "batch_setup"
            / "data"
        )

        print("\nBatch preprocess inputs")
        print(
            "These values will be applied to every burst in this batch "
            "before data reduction."
        )

        batch_preprocess_config = data_redux.configure_preprocess_defaults(
            first_burst_dir
        )

        if batch_preprocess_config is None:
            print("Batch preprocess configuration failed. Exiting.")
            return 1

        selected_analyses = choose_batch_analyses()

        if not selected_analyses:
            print("No batch analyses selected. Exiting.")
            return 0

        print("Selected batch analyses:")
        for analysis in selected_analyses:
            print(f" - {analysis}")

        batch_options = {}

        if "duration" in selected_analyses:
            duration_modes = choose_batch_duration_modes()

            if not duration_modes:
                print("Duration was selected, but no duration modes were chosen.")
                return 0

            batch_options["duration_modes"] = duration_modes

        if "spectral_time_integrated" in selected_analyses:
            print("\nChoose batch time-integrated spectral model:")
            spectral_model = choose_spectral_model()

            if spectral_model is None:
                print("Time-integrated spectral fitting was selected, but no model was chosen.")
                return 0

            print("\nChoose batch time-integrated spectral statistic:")
            spectral_statistic = choose_spectral_statistic()

            if spectral_statistic is None:
                print("Time-integrated spectral fitting was selected, but no statistic was chosen.")
                return 0

            batch_options["spectral_time_integrated"] = {
                "model": spectral_model,
                "statistic": spectral_statistic,
            }

        if "spectral_time_resolved" in selected_analyses:
            print("\nChoose batch time-resolved interval mode:")
            interval_mode = choose_time_resolved_interval_mode()

            if interval_mode is None:
                print("Time-resolved spectral fitting was selected, but no interval mode was chosen.")
                return 0

            interval_input = None

            if interval_mode == "user_intervals":
                interval_input = choose_user_defined_intervals()

                if interval_input is None:
                    print("Time-resolved spectral fitting was selected, but no user intervals were chosen.")
                    return 0

            print("\nChoose batch time-resolved spectral model:")
            spectral_model = choose_spectral_model()

            if spectral_model is None:
                print("Time-resolved spectral fitting was selected, but no model was chosen.")
                return 0

            print("\nChoose batch time-resolved spectral statistic:")
            spectral_statistic = choose_spectral_statistic()

            if spectral_statistic is None:
                print("Time-resolved spectral fitting was selected, but no statistic was chosen.")
                return 0

            batch_options["spectral_time_resolved"] = {
                "interval_mode": interval_mode,
                "interval_input": interval_input,
                "model": spectral_model,
                "statistic": spectral_statistic,
            }            

        if "lightcurve" in selected_analyses:
            lightcurve_modes = choose_batch_lightcurve_modes()

            if not lightcurve_modes:
                print("Light curve plotting was selected, but no light curve modes were chosen.")
                return 0

            batch_options["lightcurve_modes"] = lightcurve_modes            

        print("Selected batch options:")
        for key, value in batch_options.items():
            print(f" - {key}: {value}")

        run_batch_pipeline(
            manifest,
            selected_analyses,
            batch_options,
            batch_preprocess_config=batch_preprocess_config,
        )

        return 0
    
    if args.local_data_dir is not None:
        burst_dir = Path(args.local_data_dir).expanduser().resolve()

        if not burst_dir.is_dir():
            print(f"Error: local data directory not found: {burst_dir}")
            return 1

        print(f"\nUsing local data directory: {burst_dir}")

        preprocess_config = data_redux.configure_preprocess_defaults(
            burst_dir
        )

        if preprocess_config is None:
            print("Preprocess configuration failed. Stopping.")
            return 1

    else:
        user_input = input("Enter GRB name or burst number: ").strip()

        if user_input.upper().startswith("GRB"):
            user_input = user_input[3:]

        if not user_input.isdigit() or len(user_input) != 9:
            print("Error: input must be 9 digits.")
            return 1

        preprocess_burst_dir = _batch_burst_dir_from_trigger(user_input)

        print("\nPreprocess inputs")
        print(
            "These values will be saved before file download "
            "and used during data reduction."
        )

        preprocess_config = data_redux.configure_preprocess_defaults(
            preprocess_burst_dir
        )

        if preprocess_config is None:
            print("Preprocess configuration failed. Stopping.")
            return 1

        burst_dir = GRB_name.run(
            user_input,
            use_bgo=preprocess_config.use_bgo,
        )

        if not burst_dir:
            print("Stopping (could not prepare GRB data).")
            return 1

    prep = data_redux.run(burst_dir)
    if not prep:
        print("Stopping (data reduction failed).")
        return 1
    
    session = {
        'prep': prep,
        'bb_result': None,
        'bkgd_fit': None,
        'duration_result': None,
        'mgf_temp_result': None,
        'spectral_result': None,
    }

    print("\nRunning Bayesian Blocks (pipeline step)...")
    session["bb_result"] = BB_analysis.run(session)
    if session["bb_result"] is None:
        print("Stopping (Bayesian Blocks failed).")
        return 1
    
    print("\nRunning background fitting (pipeline step)...")
    session["bkgd_fit"] = bkgd_fit.run(session)
    if session["bkgd_fit"] is None:
        print("Stopping (background fitting failed).")
        return 1

    while True:
        show_analysis_menu()
        choice = input("Choose an option: ").strip()

        if choice == "0":
            print("Exiting.")
            return 0

        if not choice.isdigit():
            print("Please enter a number.")
            continue

        idx = int(choice)
        if not (1 <= idx <= len(ANALYSES)):
            print('Please enter a number.')
            continue
        
        label, fn = ANALYSES[idx - 1]
        
        if label == 'Light curve plotting':
            run_lightcurve_menu(session)
            continue

        if label == 'Duration calculation':
            run_duration_menu(session)
            continue

        if label == 'Spectral fitting':
            run_spectral_menu(session)
            continue

        print(f"\nRunning {label}...")
        result = fn(session)

        if fn == BB_analysis.run:
            session["bb_result"] = result
            # The background model depends on the Bayesian-Block-defined burst
            # interval, so recompute it whenever the block solution changes.
            if result is not None:
                print('Re-running background fitting with updated Bayesian Blocks...')
                session["bkgd_fit"] = bkgd_fit.run(session)
                
        elif fn == MGF_temp_test.run:
            session["mgf_temp_result"] = result

# if __name__ == "__main__":
#     raise SystemExit(main())