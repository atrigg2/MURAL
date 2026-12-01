"""Command-line entry point for the Fermi GBM burst analysis pipeline.

This module coordinates data acquisition, preprocessing, Bayesian-Blocks
analysis, background fitting, duration measurements, temporal tests,
spectral fitting, and light-curve generation for individual bursts or
CSV-defined batch runs. TNC is the default spectral optimizer; the optional
TNC-to-Nelder-Mead fallback is offered for time-integrated P-stat analysis.
Fitter persistence and the native explicit/adaptive background controls
are available through the Python APIs, not interactive menu options.
"""

from pathlib import Path
from dataclasses import replace
import json
from contextlib import nullcontext
import os
import re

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
from .missions.fermi_gbm.inventory import inventory_detectors
from .missions.fermi_gbm.adapter import (
    build_detector_specs, nearby_local_trigger_directories,
)
from .config_loader import analysis_output_directory
from . import localize_trigger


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
        "--catalog-background-plan", default=None,
        help=("Optional Stage 4 JSON plan with explicit per-event fitting "
              "intervals; requires an entry for every batch event."),
    )

    parser.add_argument(
        "--output-root", default=None,
        help="Explicit directory for batch results, per-event configs, and plots.",
    )
    parser.add_argument(
        "--archive-root", default="/GBMdata/triggers",
        help="Read-only local GBM trigger archive used for parent associations.",
    )
    parser.add_argument(
        "--detectors", default=None,
        help="Single-event detector override, e.g. n4,n8 (optional).",
    )
    parser.add_argument("--ra", type=float, default=None)
    parser.add_argument("--dec", type=float, default=None)
    parser.add_argument("--event-t0", type=float, default=0.0)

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


def show_spectral_method_menu(allow_fallback=False):

    """Display the available spectral optimizers.

    Args:
        allow_fallback (bool, optional): If True, display the TNC plus
            Nelder-Mead option. Default is False.
    """

    print('\nSpectral fit method options:')
    print(' 1. TNC [default]')
    print(' 2. Nelder-Mead')
    print(' 3. SLSQP')
    if allow_fallback:
        print(' 4. TNC with Nelder-Mead fallback')
    print(' 0. Back')


def choose_spectral_method(allow_fallback=False):

    """Prompt for a spectral optimizer.

    Args:
        allow_fallback (bool, optional): If True, allow TNC with Nelder-Mead
            fallback. Default is False.

    Returns:
        (str): Optimizer name, ``"TNC+Nelder-Mead"`` for the combined option,
            or None if cancelled. Callers translate the combined option to
            TNC with ``optimizer_fallback=True``.
    """

    while True:
        show_spectral_method_menu(allow_fallback=allow_fallback)
        choice = input('Choose a spectral fit method [1]: ').strip()

        if choice == '0':
            return None
        elif choice in ('', '1'):
            return 'TNC'
        elif choice == '2':
            return 'Nelder-Mead'
        elif choice == '3':
            return 'SLSQP'
        elif choice == '4' and allow_fallback:
            return 'TNC+Nelder-Mead'
        else:
            print('Invalid option.')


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

        method = choose_spectral_method(
            allow_fallback=(mode == "time_integrated" and statistic.lower() == "pstat")
        )
        if method is None:
            continue

        if mode == 'time_integrated':
            optimizer_fallback = method == 'TNC+Nelder-Mead'
            print('\nRunning time-integrated spectral analysis...')
            session['spectral_result'] = spectral_fitting.run(
                session,
                mode='time_integrated',
                model=model,
                statistic=statistic,
                method="TNC" if optimizer_fallback else method,
                optimizer_fallback=optimizer_fallback,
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
                method=method,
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
    than duplicated in the aggregate batch-results CSV. When optimizer
    fallback is enabled, the row also records the selected method, retry
    and selection reasons, and per-attempt status, statistic, error and plot.

    Args:
        batch_row (dict): Mutable aggregate batch-results row.
        prefix (str): Column-name prefix identifying the spectral analysis mode.
        spectral_result: Spectral-fitting result object to summarize.
    """

    if spectral_result is None:
        return

    # Keep completion separate from convergence and scientific quality.
    # A GDT fitter can return parameters even if its optimizer did not converge.
    fit_completed = getattr(spectral_result, "fitter", None) is not None
    batch_row[f"{prefix}_fit_status"] = (
        "completed" if fit_completed else "missing_measurement"
    )
    batch_row[f"{prefix}_completed"] = fit_completed
    batch_row[f"{prefix}_model"] = spectral_result.model_name
    batch_row[f"{prefix}_statistic"] = spectral_result.statistic_name
    method = getattr(spectral_result, "method_name", None)
    if method is not None:
        batch_row[f"{prefix}_method"] = method
    attempts = getattr(spectral_result, "optimizer_attempts", None)
    if attempts is not None:
        batch_row[f"{prefix}_fallback_attempted"] = "Nelder-Mead" in attempts
        batch_row[f"{prefix}_fallback_reason"] = spectral_result.fallback_reason
        batch_row[f"{prefix}_selection_reason"] = spectral_result.selection_reason
        for name, label in (("TNC", "tnc"), ("Nelder-Mead", "nelder_mead")):
            info = attempts.get(name, {})
            for key in ("status", "optimizer_success", "optimizer_message", "fit_statistic", "error", "plot"):
                batch_row[f"{prefix}_{label}_{key}"] = info.get(key)
    # Preserve optimizer diagnostics in both event-level and interval-level CSVs.
    batch_row[f"{prefix}_optimizer_success"] = getattr(
        spectral_result, "optimizer_success", None
    )
    batch_row[f"{prefix}_optimizer_message"] = getattr(
        spectral_result, "optimizer_message", None
    )
    optimizer_success = getattr(spectral_result, "optimizer_success", None)
    batch_row[f"{prefix}_optimizer_status"] = (
        "unknown" if optimizer_success is None
        else "converged" if bool(optimizer_success) else "nonconverged"
    )
    quality_flags = getattr(spectral_result, "quality_flags", None) or []
    batch_row[f"{prefix}_quality_flagged"] = bool(quality_flags)
    batch_row[f"{prefix}_quality_status"] = (
        "flagged" if quality_flags else "no_flags_recorded"
    )
    batch_row[f"{prefix}_quality_flags"] = ";".join(quality_flags)
    bound_flags = [flag for flag in quality_flags
                   if flag.startswith(("parameter_at_lower_bound:",
                                       "parameter_at_upper_bound:"))]
    batch_row[f"{prefix}_parameter_bound_status"] = (
        "at_bound" if bound_flags else "no_bound_flag_recorded"
    )
    batch_row[f"{prefix}_parameter_bound_flags"] = ";".join(bound_flags)
    if quality_flags:
        batch_row[f"{prefix}_quality_suggestion"] = (
            "Fit may be unconstrained: try another spectral fit method "
            "and compare statistic and parameter uncertainties."
        )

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
    batch_row[f"{prefix}_parameters_status"] = (
        "available" if parameters else "missing_measurement"
    )

    if parameters is not None:
        for parameter in parameters:
            name = parameter.get("name")

            if name == "index":
                batch_row[f"{prefix}_index_value"] = parameter.get("value")
            elif name == "Epeak":
                batch_row[f"{prefix}_epeak_value"] = parameter.get("value")

    fluence = getattr(spectral_result, "fluence", None)
    batch_row[f"{prefix}_fluence_status"] = (
        "available" if fluence is not None else "missing_measurement"
    )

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


def _spectral_interval_rows(batch_row, spectral_result):

    """Build one catalog row per successfully fitted spectral interval.

    Keep the aggregate batch table at one row per catalog event.  The separate
    interval table preserves the detector list, fit statistic, source bounds,
    GOF, fluence, and *every* parameter (including asymmetric errors) without
    guessing the parameter names of different spectral models.
    """

    fitted_intervals = getattr(spectral_result, "resolved_results", None)

    if fitted_intervals is None:
        raise ValueError(
            "Time-resolved spectral result is missing resolved_results."
        )

    interval_rows = []

    for interval_index, fitted in enumerate(fitted_intervals, start=1):
        if fitted is None:
            raise ValueError(
                f"Time-resolved interval {interval_index} has no fit result."
            )

        row = {
            "catalog_event_id": batch_row["catalog_event_id"],
            "parent_trigger_name": batch_row.get("parent_trigger_name"),
            "event_met": batch_row.get("event_met"),
            "event_t0": batch_row.get("event_t0"),
            "interval_index": interval_index,
            "detectors": ",".join(fitted.detectors),
        }

        _add_spectral_result_to_batch_row(row, "spectral", fitted)

        # Numbered parameter columns retain duplicate names (e.g. two
        # blackbodies) and model-specific parameters without collisions.
        for parameter_index, parameter in enumerate(
            getattr(fitted, "parameters", None) or [], start=1
        ):
            prefix = f"parameter_{parameter_index:02d}"
            for key in (
                "name", "value", "err_minus", "err_plus",
                "unit", "description", "confidence_level",
            ):
                row[f"{prefix}_{key}"] = parameter.get(key)

        interval_rows.append(row)

    return interval_rows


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


def _write_batch_missing_files_log(error, output_dir=None):

    """Append missing detector-file details to the batch error log.

    Args:
        error: Missing-detector-files exception containing the burst name,
            data directory, detector-selection source, and missing-file list.
    """

    output_dir = Path(output_dir) if output_dir is not None else Path.home() / "MURAL_batch_results"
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


def _write_batch_analysis_error_log(trigger_name, analysis_name, exc, output_dir=None):

    """Append an analysis failure and traceback to the batch error log.

    Args:
        trigger_name: Nine-digit trigger identifier, optionally prefixed
            with ``"GRB"``.
        analysis_name (str): Name of the analysis stage that failed.
        exc (Exception): Exception raised by the analysis.
    """

    output_dir = Path(output_dir) if output_dir is not None else Path.home() / "MURAL_batch_results"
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


def _batch_output_paths(output_root=None):
    """Resolve explicit batch products; never use an implicit temp directory."""
    override = (os.environ.get("MURAL_BATCH_RESULTS_FILE")
                or os.environ.get("MGF_BATCH_RESULTS_FILE"))
    chosen_root = (output_root or os.environ.get("MURAL_BATCH_OUTPUT_ROOT")
                   or (Path(override).expanduser().parent if override else None)
                   or (Path.home() / "MURAL_batch_results"))
    root = Path(chosen_root).expanduser().resolve()
    result = (Path(override).expanduser().resolve() if override
              else root / "batch_results.csv")
    if root != result.parent:
        raise ValueError("Batch CSV must be in the chosen output root")
    root.mkdir(parents=True, exist_ok=True)
    return root, result


def _write_batch_tables(rows, intervals, output_file):
    """Checkpoint after every event; partial files are in the chosen root."""
    path = Path(output_file)
    partial = path.with_suffix(path.suffix + ".partial")
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.replace(path)
    if intervals:
        interval_path = path.with_name(
            f"{path.stem}_time_resolved_intervals.csv"
        )
        partial = interval_path.with_suffix(interval_path.suffix + ".partial")
        pd.DataFrame(intervals).to_csv(partial, index=False)
        partial.replace(interval_path)


def _catalog_text(row, name):
    value = row.get(name)
    if value is None or pd.isna(value):
        return None
    value = str(value).strip()
    return value or None


def _catalog_trigger_name(value):
    if value is None:
        return None
    name = str(value).strip().removeprefix("GRB").removeprefix("bn")
    if not re.fullmatch(r"[0-9]{9}", name):
        raise ValueError(f"Invalid parent trigger identifier: {value!r}")
    return name


def _catalog_detectors_override(row):
    value = _catalog_text(row, "det") or _catalog_text(row, "DET")
    if not value:
        return None
    names = []
    for code in re.split(r"[+,\s]+", value.lower()):
        if not code:
            continue
        # Catalog NaI identifiers are 0..9,a,b.  Bare "b" means NaI nb,
        # whereas only b0/b1 designate the BGO detectors.
        name = code if code.startswith("n") or code in ("b0", "b1") else f"n{code}"
        if name not in {
            "n0", "n1", "n2", "n3", "n4", "n5", "n6",
            "n7", "n8", "n9", "na", "nb", "b0", "b1",
        }:
            raise ValueError(f"Invalid GBM detector override: {code!r}")
        if name in names:
            raise ValueError(f"Duplicate detector override: {name}")
        names.append(name)
    return names or None


def _catalog_local_detector_selection(burst_dir, *, event_t0,
                                      localization_override, detector_override,
                                      use_bgo):
    """Use the same event-time geometry and explicit overrides as acquisition."""
    if detector_override is not None:
        chosen = list(detector_override)
        selection_source = "catalog DET override"
    elif localization_override is not None:
        geometry = localize_trigger.select_detectors_from_radec(
            trigger_directory=burst_dir,
            ra=localization_override["ra"],
            dec=localization_override["dec"],
            error_radius=localization_override.get("error_radius"),
            localization_source=localization_override.get("localization_source", "catalog"),
            event_t0=event_t0,
        )
        chosen = list(geometry["selected_detectors"]["all_selected"])
        selection_source = "catalog RA/Dec spacecraft geometry"
    else:
        # No pointing information: make inventory fallback explicit in results.
        inventory = inventory_detectors(burst_dir)
        chosen = [name for name in (
            "n0", "n1", "n2", "n3", "n4", "n5", "n6",
            "n7", "n8", "n9", "na", "nb", "b0", "b1",
        ) if name in inventory]
        selection_source = "no localization: explicit local-inventory fallback"
    selected = GRB_name._apply_bgo_preference(chosen, use_bgo)
    if not selected:
        raise RuntimeError("Detector selection returned no usable detectors")
    return list(selected), selection_source


def _candidate_parent_dirs(manifest, row_index, row, archive_root):
    """Explicit parent, local data, then adjacent triggered rows."""
    pairs, seen = [], set()

    def offer(name, directory=None):
        name = _catalog_trigger_name(name)
        if name is None or name in seen:
            return
        seen.add(name)
        path = (Path(directory).expanduser().resolve() if directory
                else archive_root / f"bn{name}")
        pairs.append((name, path))

    explicit = _catalog_text(row, "parent_trigger_name")
    own_trigger = _catalog_text(row, "trigger_name")
    own_data = _catalog_text(row, "data_dir")
    parent_data = _catalog_text(row, "parent_data_dir")
    if explicit:
        offer(explicit, parent_data or own_data)
    if own_trigger:
        offer(own_trigger, own_data or parent_data)
    if not own_trigger and own_data and not explicit:
        # A direct local readout is a valid association even in a one-row subset.
        match = re.search(r"bn([0-9]{9})", own_data)
        if match:
            offer(match.group(1), own_data)
        else:
            for product in Path(own_data).glob("*_tte_*_bn?????????_*"):
                match = re.search(r"bn([0-9]{9})", product.name)
                if match:
                    offer(match.group(1), own_data)
                    break
    for candidate in _batch_parent_trigger_candidates(manifest, row_index):
        offer(candidate)
    return pairs, seen


def _resolve_catalog_parent(manifest, row_index, row, archive_root):
    """Choose closest *verified* TTE-covered parent, never nearest name only."""
    event_met = row.get("event_met")
    event_met = None if event_met is None or pd.isna(event_met) else float(event_met)
    pairs, seen = _candidate_parent_dirs(manifest, row_index, row, archive_root)
    is_triggered = bool(_catalog_text(row, "trigger_name"))

    def covers(items):
        matches = []
        for name, directory in items:
            if not directory.is_dir():
                continue
            if event_met is None:
                if is_triggered and name == _catalog_trigger_name(row["trigger_name"]):
                    matches.append((name, directory, 0.0))
                continue
            try:
                offset = data_redux.event_time_from_met(directory, event_met)
            except (ValueError, OSError, RuntimeError):
                continue
            matches.append((name, directory, float(offset)))
        return matches

    matches = covers(pairs)
    if is_triggered:
        expected = _catalog_trigger_name(row["trigger_name"])
        matches = [item for item in matches if item[0] == expected]
    if not matches and not is_triggered:
        # Subset manifests may lack the triggered catalog row.  Search the
        # configured local archive only when the narrow candidates fail.
        discovery = []
        for directory in nearby_local_trigger_directories(archive_root, event_met):
            name = directory.name.removeprefix("bn")
            if name not in seen and re.fullmatch(r"[0-9]{9}", name):
                discovery.append((name, directory))
        matches = covers(discovery)
    if not matches:
        # A known triggered event can acquire its missing GBM readout through
        # the existing GRB_name download path. EventMET offset and geometry
        # must be verified again *after* its actual TTE files exist.
        if (is_triggered and _catalog_text(row, "data_dir") is None):
            name = _catalog_trigger_name(row["trigger_name"])
            directory = archive_root / f"bn{name}"
            if not directory.is_dir():
                return name, directory, None
        raise FileNotFoundError(
            "No local GBM parent with verified TTE coverage for "
            f"EventMET={event_met}; candidates={[name for name, _ in pairs]}"
        )
    matches.sort(key=lambda item: abs(item[2]))
    return matches[0]


def run_batch_pipeline(manifest, selected_analyses, batch_options,
                       batch_preprocess_config=None, *, output_root=None,
                       archive_root="/GBMdata/triggers",
                       catalog_background_plan=None):
    """Run catalog events with one durable status row per input event.

    Each event has an isolated output directory. Raw TTE/response files are
    read-only inputs, even when ``data_dir`` is supplied by the manifest.
    The optional catalog background plan invokes the separate NaI-only pilot
    fitter, not the native explicit-window or adaptive background API. Its
    energy-sliced backgrounds are not guaranteed to match the full-channel
    spectral inputs. The default batch background path remains unchanged.
    """
    archive_root = Path(archive_root).expanduser().resolve()
    output_root, output_file = _batch_output_paths(output_root)
    if output_root == archive_root or archive_root in output_root.parents:
        raise ValueError("Catalog output cannot be written to the raw GBM archive")
    print("\nPreparing batch pipeline...")
    print(f"Number of bursts: {len(manifest)}")
    print(f"Output root: {output_root}")
    batch_rows, spectral_interval_rows = [], []

    for row_index, row in manifest.iterrows():
        event_id = f"catalog_{int(row_index):04d}"
        trigger_name = _catalog_text(row, "trigger_name")
        event_met = row.get("event_met")
        event_met = None if event_met is None or pd.isna(event_met) else float(event_met)
        event_utc = _catalog_text(row, "event_utc")
        record = {
            "catalog_event_id": event_id, "row_index": row_index,
            "event_met": event_met, "event_utc": event_utc,
            "trigger_name": trigger_name,
            "status": "skipped", "failure_stage": None, "error": None,
        }
        # Explicitly distinguish measurements that were never obtained from
        # completed but questionable fits. Do not infer optimizer convergence.
        if "duration" in selected_analyses:
            for mode in batch_options.get("duration_modes", []):
                record[f"{mode}_measurement_status"] = "not_available"
                record[f"{mode}_uncertainty_status"] = "not_available"
        if "spectral_time_integrated" in selected_analyses:
            record["time_integrated_fit_status"] = "not_run"
            record["time_integrated_optimizer_status"] = "not_available"
            record["time_integrated_parameter_bound_status"] = "not_evaluated"
            record["time_integrated_quality_status"] = "not_evaluated"
            record["time_integrated_parameters_status"] = "not_available"
            record["time_integrated_fluence_status"] = "not_available"
        if "spectral_time_resolved" in selected_analyses:
            record["time_resolved_fit_status"] = "not_run"
            record["time_resolved_optimizer_status"] = "not_available"
            record["time_resolved_parameter_bound_status"] = "not_evaluated"
            record["time_resolved_quality_status"] = "not_evaluated"
        for source, target in (("saturated", "input_saturated"),
                               ("most_probable_source", "input_source"),
                               ("ra", "input_ra"), ("dec", "input_dec")):
            if source in row.index:
                record[target] = row[source]
        stage = "parent_association"
        try:
            parent_trigger, parent_dir, event_t0 = _resolve_catalog_parent(
                manifest, row_index, row, archive_root
            )
            record["parent_trigger_name"] = parent_trigger
            record["event_t0"] = event_t0
            localization = _localization_override_from_batch_row(row)
            if localization:
                record["localization_source"] = localization["localization_source"]
                record["localization_ra"] = localization["ra"]
                record["localization_dec"] = localization["dec"]
            selected_override = _catalog_detectors_override(row)
            use_bgo = (batch_preprocess_config.use_bgo
                       if batch_preprocess_config is not None else True)
            stage = "file_preparation"
            supplied_dir = _catalog_text(row, "data_dir")
            if supplied_dir:
                burst_dir = Path(supplied_dir).expanduser().resolve()
                if not burst_dir.is_dir():
                    raise FileNotFoundError(f"Local data directory missing: {burst_dir}")
                selected_names, selection_source = _catalog_local_detector_selection(
                    burst_dir, event_t0=event_t0,
                    localization_override=localization,
                    detector_override=selected_override,
                    use_bgo=use_bgo,
                )
                print(f"Using existing local data: {burst_dir}")
            else:
                if batch_options.get("local_only", False):
                    raise FileNotFoundError(
                        f"LOCAL-ONLY: no data_dir for {event_id}; GBM downloads are disabled"
                    )
                prepared = GRB_name.run_for_trigger(
                    parent_trigger,
                    detector_override=selected_override,
                    localization_override=localization,
                    use_bgo=use_bgo,
                    output_name=event_id,
                    output_root=output_root / "events",
                    source_data_dir=parent_dir if parent_dir.is_dir() else None,
                    localization_channels=batch_options.get(
                        "localization_channels", "standard"
                    ),
                    event_t0=event_t0 if event_t0 is not None else 0.0,
                    return_selection=True,
                )
                if prepared is None:
                    raise RuntimeError("GBM file preparation returned no result")
                burst_dir, selected_names = prepared
                burst_dir = Path(burst_dir).expanduser().resolve()
                selection_source = ("catalog DET override" if selected_override
                                    else "catalog RA/Dec or GBM localization")
                if event_t0 is None:
                    # Triggered event whose readout was unavailable until
                    # acquisition. Never assume its catalog EventMET is T0=0.
                    event_t0 = (data_redux.event_time_from_met(burst_dir, event_met)
                                if event_met is not None else 0.0)
                    if localization is not None and selected_override is None:
                        final_names, final_source = _catalog_local_detector_selection(
                            burst_dir, event_t0=event_t0,
                            localization_override=localization,
                            detector_override=None, use_bgo=use_bgo,
                        )
                        if list(selected_names) != list(final_names):
                            # The event-time spacecraft attitude changed the
                            # selection; ensure newly chosen responses/TTE.
                            prepared = GRB_name.run_for_trigger(
                                parent_trigger, detector_override=None,
                                localization_override=localization,
                                use_bgo=use_bgo, output_name=event_id,
                                output_root=output_root / "events",
                                source_data_dir=None,
                                localization_channels=batch_options.get(
                                    "localization_channels", "standard"
                                ), event_t0=event_t0, return_selection=True,
                            )
                            if prepared is None:
                                raise RuntimeError("Event-time detector preparation failed")
                            burst_dir, selected_names = prepared
                            burst_dir = Path(burst_dir).expanduser().resolve()
                        selection_source = final_source
            record["event_t0"] = event_t0
            record["detector_selection_source"] = selection_source
            record["selected_detectors"] = ",".join(selected_names)
            stage = "preprocess"
            config_root = output_root / "events" / event_id
            with analysis_output_directory(burst_dir, config_root):
                if batch_preprocess_config is not None:
                    cfg = replace(batch_preprocess_config, burst_dir=burst_dir)
                    _save_batch_preprocess_defaults(burst_dir, cfg)
                else:
                    # For existing event configs this may be interactive; the
                    # batch CLI normally supplies a shared preprocess config.
                    cfg = data_redux.load_preprocess_config(burst_dir)
                if cfg is None:
                    raise RuntimeError("No preprocessing configuration")
                specs = build_detector_specs(
                    inventory_detectors(burst_dir), selected_names,
                    nai_energy_range=(cfg.nai_emin, cfg.nai_emax),
                    bgo_energy_range=(cfg.bgo_emin, cfg.bgo_emax),
                )
                if not cfg.use_bgo:
                    specs = [spec for spec in specs if spec.background_group != "bgo"]
                if not specs:
                    raise RuntimeError("No detectors remain after BGO policy")
                prep = data_redux.run(
                    burst_dir, event_t0=event_t0, detector_specs=specs
                )
                if prep is None:
                    raise RuntimeError("Preprocessing returned no result")
                record["preprocess_detectors"] = ",".join(
                    det.spec.name for det in prep.prepared_detectors
                )
                record["preprocess_detector_count"] = len(prep.prepared_detectors)
                session = {"prep": prep, "bb_result": None, "bkgd_fit": None,
                           "duration_result": None, "mgf_temp_result": None,
                           "spectral_result": None}
                stage = "bayesian_blocks"
                session["bb_result"] = BB_analysis.run(session)
                if session["bb_result"] is None:
                    raise RuntimeError("Bayesian Blocks returned no result")
                if len(session["bb_result"].edges) < 4:
                    record["t90_status"] = "no_burst_interval"
                    raise RuntimeError("No resolved Bayesian Blocks burst interval")
                stage = "background"
                if catalog_background_plan is None:
                    session["bkgd_fit"] = bkgd_fit.run(session)
                    record["background_strategy"] = "legacy"
                else:
                    # Load the experimental catalog background path only
                    # when an explicit plan is supplied.
                    from . import catalog_background
                    policy = catalog_background.select_plan_entry(
                        catalog_background_plan, parent_trigger, event_met
                    )
                    session["bkgd_fit"] = catalog_background.run(session, policy)
                    record["background_strategy"] = "catalog_multi_interval_polynomial"
                    record["background_polynomial_order"] = int(
                        session["bkgd_fit"].nai.best_order
                    )
                    record["background_fit_ranges"] = json.dumps(
                        policy["fit_ranges"]
                    )
                if session["bkgd_fit"] is None:
                    raise RuntimeError("Background fit returned no result")
                record["background_groups"] = ",".join(session["bkgd_fit"].groups)

                if "duration" in selected_analyses:
                    for mode in batch_options.get("duration_modes", []):
                        stage = f"duration_{mode}"
                        try:
                            result = t90_analysis.run(session, mode=mode)
                        except (RuntimeError, ValueError) as exc:
                            if (mode == "t90" and
                                str(exc) in (
                                    "Background-subtracted burst interval has no positive net counts.",
                                    "Invalid background rates, exposures, or time coordinates.",
                                )):
                                record["t90_completed"] = False
                                record["t90_measurement_status"] = "missing_measurement"
                                record["t90_uncertainty_status"] = "not_available"
                                record["t90_failure_type"] = (
                                    "no_positive_net_counts" if isinstance(exc, RuntimeError)
                                    else "invalid_background_inputs"
                                )
                                record["t90_error"] = str(exc)
                                record["status"] = "partial"
                                continue
                            raise
                        if result is None:
                            raise RuntimeError(f"Duration {mode} returned no result")
                        session["duration_result"] = result
                        if result is not None:
                            prefix = result.mode
                            timing_quality = getattr(result, "quality", {}) or {}
                            record.update({
                                f"{prefix}_completed": True,
                                f"{prefix}_measurement_status": "available",
                                f"{prefix}_duration": result.duration,
                                f"{prefix}_duration_err": result.duration_err,
                                f"{prefix}_t_lo": result.t_lo,
                                f"{prefix}_t_hi": result.t_hi,
                                f"{prefix}_quality_class": timing_quality.get("quality_class"),
                                f"{prefix}_uncertainty_status": timing_quality.get(
                                    "duration_uncertainty_status", "not_estimated"
                                ),
                                f"{prefix}_uncertainty_method": timing_quality.get(
                                    "duration_uncertainty_method", "not_estimated"
                                ),
                            })
                if "mgf_temp" in selected_analyses:
                    stage = "mgf_temp"
                    result = MGF_temp_test.run(session)
                    if result is None:
                        raise RuntimeError("MGF temporal test returned no result")
                    session["mgf_temp_result"] = result
                    if result is not None:
                        for key, value in vars(result).items():
                            if isinstance(value, (str, int, float, bool)):
                                record[f"mgf_{key}"] = value
                if "spectral_time_integrated" in selected_analyses:
                    stage = "spectral_time_integrated"
                    options = batch_options["spectral_time_integrated"]
                    fit = spectral_fitting.run(
                        session, mode="time_integrated",
                        model=options["model"], statistic=options["statistic"],
                        method=options.get("method", "TNC"),
                        optimizer_fallback=options.get("optimizer_fallback", False),
                    )
                    if fit is None:
                        raise RuntimeError("Time-integrated spectral fit returned no result")
                    session["spectral_result"] = fit
                    if fit is not None:
                        _add_spectral_result_to_batch_row(record, "time_integrated", fit)
                if "spectral_time_resolved" in selected_analyses:
                    stage = "spectral_time_resolved"
                    options = batch_options["spectral_time_resolved"]
                    fit = spectral_fitting.run(
                        session, mode="time_resolved",
                        interval_mode=options["interval_mode"],
                        interval_input=options["interval_input"],
                        model=options["model"], statistic=options["statistic"],
                        method=options.get("method", "TNC"),
                    )
                    if fit is None:
                        raise RuntimeError("Time-resolved spectral fit returned no result")
                    session["spectral_result"] = fit
                    if fit is not None:
                        intervals = _spectral_interval_rows(record, fit)
                        if not intervals:
                            raise RuntimeError("Time-resolved fit produced no intervals")
                        spectral_interval_rows.extend(intervals)
                        record.update({
                            "time_resolved_model": options["model"],
                            "time_resolved_statistic": options["statistic"],
                            "time_resolved_method": options.get("method", "TNC"),
                            "time_resolved_quality_flagged": any(
                                bool(getattr(item, "quality_flags", None)) for item in fit.resolved_results
                            ),
                            "time_resolved_fit_status": "completed",
                            "time_resolved_optimizer_status": (
                                "nonconverged_present" if any(
                                    getattr(item, "optimizer_success", None) is False
                                    for item in fit.resolved_results
                                ) else "unknown_present" if any(
                                    getattr(item, "optimizer_success", None) is None
                                    for item in fit.resolved_results
                                ) else "all_converged"
                            ),
                            "time_resolved_parameter_bound_status": (
                                "at_bound" if any(
                                    str(flag).startswith(("parameter_at_lower_bound:",
                                                          "parameter_at_upper_bound:"))
                                    for item in fit.resolved_results
                                    for flag in (getattr(item, "quality_flags", None) or [])
                                ) else "no_bound_flag_recorded"
                            ),
                            "time_resolved_quality_status": (
                                "flagged" if any(
                                    bool(getattr(item, "quality_flags", None))
                                    for item in fit.resolved_results
                                ) else "no_flags_recorded"
                            ),
                            "time_resolved_interval_mode": options["interval_mode"],
                            "time_resolved_interval_count": len(intervals),
                            "time_resolved_completed": bool(intervals),
                        })
                if "lightcurve" in selected_analyses:
                    for mode in batch_options.get("lightcurve_modes", []):
                        stage = f"lightcurve_{mode}"
                        try:
                            lightcurve_plot.run(session, mode=mode)
                        except Exception as exc:
                            _write_batch_analysis_error_log(
                                parent_trigger, stage, exc, output_dir=output_root
                            )
                            record[f"lightcurve_{mode}_created"] = False
                            record[f"lightcurve_{mode}_error"] = str(exc)
                            record["status"] = "partial"
                        else:
                            record[f"lightcurve_{mode}_created"] = True
                if record["status"] != "partial":
                    record["status"] = "completed"
                record["failure_stage"] = None
        except Exception as exc:
            record["status"] = "error"
            record["failure_stage"] = stage
            record["error"] = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, GRB_name.MissingDetectorFilesError):
                _write_batch_missing_files_log(exc, output_dir=output_root)
            _write_batch_analysis_error_log(
                trigger_name or record.get("parent_trigger_name") or event_id,
                stage, exc, output_dir=output_root,
            )
            print(f"Event {event_id} failed at {stage}: {exc}")
        finally:
            batch_rows.append(record)
            _write_batch_tables(batch_rows, spectral_interval_rows, output_file)
            print(f"Catalog event {event_id}: {record['status']}")

    results = pd.DataFrame(batch_rows)
    print("\nBatch results:")
    print(results)
    print(f"Saved batch results: {output_file}")
    if spectral_interval_rows:
        print("Saved time-resolved interval results:", output_file.with_name(
            f"{output_file.stem}_time_resolved_intervals.csv"
        ))
    return results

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
            (Path(args.output_root).expanduser().resolve()
             if args.output_root else Path.home() / "MURAL_batch_results")
            / "batch_setup" / "data"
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

        print("\nChoose fallback localization energy band:")
        print("  1. Standard (~50–300 keV) [default]")
        print("  2. Low (~10–50 keV; legacy Band Soft)")

        localization_choice = input(
            "Selection [1]: "
        ).strip()

        if localization_choice in ("", "1"):
            batch_options["localization_channels"] = "standard"
        elif localization_choice == "2":
            batch_options["localization_channels"] = "low"
        else:
            print("Invalid localization energy-band selection.")
            return 0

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

            print("\nChoose batch time-integrated spectral fit method:")
            spectral_method = choose_spectral_method(
                allow_fallback=(spectral_statistic.lower() == "pstat")
            )

            if spectral_method is None:
                print("Time-integrated spectral fitting was selected, but no method was chosen.")
                return 0

            optimizer_fallback = spectral_method == "TNC+Nelder-Mead"
            batch_options["spectral_time_integrated"] = {
                "model": spectral_model,
                "statistic": spectral_statistic,
                "method": "TNC" if optimizer_fallback else spectral_method,
                "optimizer_fallback": optimizer_fallback,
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

            print("\nChoose batch time-resolved spectral fit method:")
            spectral_method = choose_spectral_method()

            if spectral_method is None:
                print("Time-resolved spectral fitting was selected, but no method was chosen.")
                return 0

            batch_options["spectral_time_resolved"] = {
                "interval_mode": interval_mode,
                "interval_input": interval_input,
                "model": spectral_model,
                "statistic": spectral_statistic,
                "method": spectral_method,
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

        catalog_background_plan = None
        if args.catalog_background_plan is not None:
            with Path(args.catalog_background_plan).expanduser().open() as f:
                catalog_background_plan = json.load(f)

        run_batch_pipeline(
            manifest,
            selected_analyses,
            batch_options,
            batch_preprocess_config=batch_preprocess_config,
            output_root=args.output_root,
            archive_root=args.archive_root,
            catalog_background_plan=catalog_background_plan,
        )

        return 0

    single_root = (Path(args.output_root).expanduser().resolve()
                   if args.output_root else Path.home() / "MURAL_single_bursts")
    explicit_names = _catalog_detectors_override({"det": args.detectors})
    if (args.ra is None) != (args.dec is None):
        print("Error: provide both --ra and --dec, or neither.")
        return 1
    coordinate_override = (None if args.ra is None else {
        "ra": args.ra, "dec": args.dec,
        "localization_source": "CLI RA/Dec",
    })
    chosen_names = None
    if args.local_data_dir is not None:
        burst_dir = Path(args.local_data_dir).expanduser().resolve()

        if not burst_dir.is_dir():
            print(f"Error: local data directory not found: {burst_dir}")
            return 1

        print(f"\nUsing local data directory: {burst_dir}")

        local_output = single_root / "local" / burst_dir.parent.name
        with analysis_output_directory(burst_dir, local_output):
            preprocess_config = data_redux.configure_preprocess_defaults(burst_dir)
        if preprocess_config is None:
            print("Preprocess configuration failed. Stopping.")
            return 1
        chosen_names, _ = _catalog_local_detector_selection(
            burst_dir, event_t0=args.event_t0,
            localization_override=coordinate_override,
            detector_override=explicit_names,
            use_bgo=preprocess_config.use_bgo,
        )

    else:
        user_input = input("Enter GRB name or burst number: ").strip()

        if user_input.upper().startswith("GRB"):
            user_input = user_input[3:]

        if not user_input.isdigit() or len(user_input) != 9:
            print("Error: input must be 9 digits.")
            return 1

        preprocess_burst_dir = single_root / f"GRB{user_input}" / "data"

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

        print("\nChoose fallback localization energy band:")
        print("  1. Standard (~50–300 keV) [default]")
        print("  2. Low (~10–50 keV; legacy Band Soft)")

        localization_choice = input("Selection [1]: ").strip()

        if localization_choice in ("", "1"):
            localization_channels = "standard"
        elif localization_choice == "2":
            localization_channels = "low"
        else:
            print("Invalid localization energy-band selection.")
            return 1

        prepared = GRB_name.run(
            user_input,
            use_bgo=preprocess_config.use_bgo,
            localization_channels=localization_channels,
            localization_override=coordinate_override,
            detector_override=explicit_names,
            event_t0=args.event_t0,
            output_root=single_root,
            return_selection=True,
        )
        if prepared is not None:
            burst_dir, chosen_names = prepared
        if not prepared:
            print("Stopping (could not prepare GRB data).")
            return 1

    context = (analysis_output_directory(burst_dir, local_output)
               if args.local_data_dir is not None else nullcontext())
    with context:
        specs = build_detector_specs(
            inventory_detectors(burst_dir), chosen_names,
            nai_energy_range=(preprocess_config.nai_emin, preprocess_config.nai_emax),
            bgo_energy_range=(preprocess_config.bgo_emin, preprocess_config.bgo_emax),
        )
        return _run_single_analysis_loop(burst_dir, args.event_t0, specs)


def _run_single_analysis_loop(burst_dir, event_t0, detector_specs):
    """Execute one selected, configured event; never reinventory detectors."""
    prep = data_redux.run(burst_dir, event_t0=event_t0,
                          detector_specs=detector_specs)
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
