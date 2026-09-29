#!/usr/bin/env python3

from __future__ import annotations

import argparse
import configparser
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Compare recovered MGF analysis quantities against "
            "simulation truth stored in INI files."
        )
    )

    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Manifest containing the validation trigger names.",
    )

    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help=(
            "Recovered-results CSV, or a directory containing "
            "multiple result CSV files."
        ),
    )

    parser.add_argument(
        "--result-glob",
        default="shard_*.csv",
        help=(
            "Glob used when --results is a directory. "
            "Default: shard_*.csv"
        ),
    )

    parser.add_argument(
        "--ini-dir",
        type=Path,
        required=True,
        help="Directory containing the truth simulation INI files.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV containing joined validation results.",
    )

    parser.add_argument(
        "--trigger-column",
        default="trigger_name",
        help="Trigger-name column. Default: trigger_name",
    )

    parser.add_argument(
        "--recovered-t90-column",
        default="t90_duration",
    )

    parser.add_argument(
        "--recovered-alpha-column",
        default="time_integrated_index_value",
    )

    parser.add_argument(
        "--recovered-epeak-column",
        default="time_integrated_epeak_value",
    )

    parser.add_argument(
        "--recovered-fluence-column",
        default="time_integrated_energy_fluence",
    )

    parser.add_argument(
        "--recovered-emin-column",
        default="time_integrated_energy_range_0",
    )

    parser.add_argument(
        "--recovered-emax-column",
        default="time_integrated_energy_range_1",
    )

    parser.add_argument(
        "--fluence-emin",
        type=float,
        default=50.0,
        help="Truth fluence lower bound in keV. Default: 50",
    )

    parser.add_argument(
        "--fluence-emax",
        type=float,
        default=300.0,
        help="Truth fluence upper bound in keV. Default: 300",
    )

    parser.add_argument(
        "--truth-t90-section",
        default="lightcurve",
    )

    parser.add_argument(
        "--truth-t90-key",
        default="T90",
    )

    parser.add_argument(
        "--truth-spectrum-section",
        default="spectrum",
    )

    parser.add_argument(
        "--truth-spectrum-params-key",
        default="params",
    )

    parser.add_argument(
        "--truth-alpha-key",
        default="alpha",
    )

    parser.add_argument(
        "--truth-epeak-key",
        default="E_peak",
    )

    parser.add_argument(
        "--truth-fluence-key",
        default="fluence",
    )

    return parser.parse_args()


def parse_spectrum_params(value):
    params = {}

    for item in str(value).split(","):
        item = item.strip()

        if not item:
            continue

        if ":" not in item:
            raise ValueError(
                f"Malformed spectrum parameter: {item!r}"
            )

        name, raw_value = item.split(":", 1)
        params[name.strip()] = float(raw_value)

    return params


def simulation_id_from_trigger(trigger_name):
    """
    Extract the trailing numeric simulation ID.

    Examples:
        GRB00855001 -> 00855001
        SIM00855001 -> 00855001
        00855001    -> 00855001
    """
    trigger_name = str(trigger_name).strip()

    match = re.search(r"(\d+)$", trigger_name)

    if match is None:
        raise ValueError(
            "Could not determine simulation ID from trigger name: "
            f"{trigger_name!r}"
        )

    return match.group(1)


def load_truth_row(
    row,
    *,
    trigger_column,
    ini_dir,
    t90_section,
    t90_key,
    spectrum_section,
    spectrum_params_key,
    alpha_key,
    epeak_key,
    fluence_key,
):
    trigger_name = str(row[trigger_column]).strip()
    simulation_id = simulation_id_from_trigger(trigger_name)

    ini_path = ini_dir / f"{simulation_id}.ini"

    if not ini_path.is_file():
        raise FileNotFoundError(
            f"Truth INI not found for {trigger_name}: {ini_path}"
        )

    cfg = configparser.ConfigParser()
    loaded = cfg.read(ini_path)

    if not loaded:
        raise RuntimeError(
            f"Could not read truth INI: {ini_path}"
        )

    spectrum_params = parse_spectrum_params(
        cfg[spectrum_section][spectrum_params_key]
    )

    return {
        trigger_column: trigger_name,
        "truth_ini": str(ini_path),
        "truth_ra": float(cfg["position"]["Ra"]),
        "truth_dec": float(cfg["position"]["dec"]),
        "truth_t90": float(
            cfg[t90_section][t90_key]
        ),
        "truth_alpha": float(
            spectrum_params[alpha_key]
        ),
        "truth_epeak": float(
            spectrum_params[epeak_key]
        ),
        "truth_fluence": float(
            cfg[spectrum_section][fluence_key]
        ),
    }


def load_truth(args):
    manifest = pd.read_csv(
        args.manifest,
        dtype={args.trigger_column: str},
    )

    if args.trigger_column not in manifest.columns:
        raise KeyError(
            f"Manifest does not contain "
            f"{args.trigger_column!r}"
        )

    rows = [
        load_truth_row(
            row,
            trigger_column=args.trigger_column,
            ini_dir=args.ini_dir,
            t90_section=args.truth_t90_section,
            t90_key=args.truth_t90_key,
            spectrum_section=args.truth_spectrum_section,
            spectrum_params_key=args.truth_spectrum_params_key,
            alpha_key=args.truth_alpha_key,
            epeak_key=args.truth_epeak_key,
            fluence_key=args.truth_fluence_key,
        )
        for _, row in manifest.iterrows()
    ]

    truth = pd.DataFrame(rows)

    duplicated = truth[
        truth[args.trigger_column].duplicated(
            keep=False
        )
    ]

    if len(duplicated):
        names = duplicated[
            args.trigger_column
        ].unique().tolist()

        raise RuntimeError(
            f"Duplicate truth events found: {names}"
        )

    return truth


def read_result_file(file_path, trigger_column):
    if file_path.stat().st_size == 0:
        return None

    frame = pd.read_csv(
        file_path,
        dtype={trigger_column: str},
    )

    if len(frame) == 0:
        return None

    return frame


def strip_result_prefix(frame, trigger_column):
    """
    Support inventory files whose recovered columns were saved as
    result.<column>, while leaving ordinary batch_results.csv files
    untouched.
    """
    result_columns = [
        column
        for column in frame.columns
        if column.startswith("result.")
    ]

    if not result_columns:
        return frame

    columns_to_keep = [trigger_column] + result_columns

    frame = frame[columns_to_keep].copy()

    frame = frame.rename(
        columns={
            column: column.removeprefix("result.")
            for column in result_columns
        }
    )

    return frame


def load_recovered(args):
    results_path = args.results

    frames = []

    if results_path.is_file():
        frame = read_result_file(
            results_path,
            args.trigger_column,
        )

        if frame is not None:
            frame["result_file"] = str(results_path)
            frames.append(frame)

    elif results_path.is_dir():
        files = sorted(
            results_path.glob(args.result_glob)
        )

        if not files:
            raise FileNotFoundError(
                f"No recovered result files matching "
                f"{args.result_glob!r} in {results_path}"
            )

        for file_path in files:
            frame = read_result_file(
                file_path,
                args.trigger_column,
            )

            if frame is None:
                continue

            frame["result_file"] = str(file_path)
            frames.append(frame)

    else:
        raise FileNotFoundError(
            f"Recovered-results path not found: "
            f"{results_path}"
        )

    if not frames:
        raise RuntimeError(
            "Recovered result files contain no rows."
        )

    recovered = pd.concat(
        frames,
        ignore_index=True,
        sort=False,
    )

    recovered = strip_result_prefix(
        recovered,
        args.trigger_column,
    )

    if args.trigger_column not in recovered.columns:
        raise KeyError(
            f"Recovered results do not contain "
            f"{args.trigger_column!r}"
        )

    duplicated = recovered[
        recovered[args.trigger_column].duplicated(
            keep=False
        )
    ]

    if len(duplicated):
        names = duplicated[
            args.trigger_column
        ].unique().tolist()

        raise RuntimeError(
            f"Duplicate recovered events found: {names}"
        )

    return recovered


def comptonized_energy_integral(
    emin,
    emax,
    alpha,
    epeak,
):
    """
    Energy-flux shape integral for a Comptonized spectrum.

    Normalization and pivot factors cancel in ratios between
    energy bands.
    """
    if not (
        np.isfinite(emin)
        and np.isfinite(emax)
        and np.isfinite(alpha)
        and np.isfinite(epeak)
        and emin > 0
        and emax > emin
        and epeak > 0
        and alpha > -2
    ):
        return np.nan

    cutoff = (2.0 + alpha) / epeak

    value, _ = quad(
        lambda energy: (
            energy ** (alpha + 1.0)
            * np.exp(-cutoff * energy)
        ),
        emin,
        emax,
        limit=200,
    )

    return value


def require_columns(frame, columns):
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise KeyError(
            "Required recovered columns are missing: "
            + ", ".join(missing)
        )


def add_validation_quantities(validation, args):
    validation = validation.copy()

    required = [
        args.recovered_t90_column,
        args.recovered_alpha_column,
        args.recovered_epeak_column,
        args.recovered_fluence_column,
        args.recovered_emin_column,
        args.recovered_emax_column,
    ]

    require_columns(validation, required)

    validation["t90_ratio"] = (
        validation[args.recovered_t90_column]
        / validation["truth_t90"]
    )

    validation["t90_frac_error"] = (
        validation["t90_ratio"] - 1.0
    )

    validation["alpha_error"] = (
        validation[args.recovered_alpha_column]
        - validation["truth_alpha"]
    )

    validation["epeak_ratio"] = (
        validation[args.recovered_epeak_column]
        / validation["truth_epeak"]
    )

    validation["epeak_frac_error"] = (
        validation["epeak_ratio"] - 1.0
    )

    recovered_target_fluence = []

    for row in validation.itertuples(index=False):
        alpha = getattr(
            row,
            args.recovered_alpha_column,
        )
        epeak = getattr(
            row,
            args.recovered_epeak_column,
        )
        fit_emin = getattr(
            row,
            args.recovered_emin_column,
        )
        fit_emax = getattr(
            row,
            args.recovered_emax_column,
        )
        fit_fluence = getattr(
            row,
            args.recovered_fluence_column,
        )

        numerator = comptonized_energy_integral(
            args.fluence_emin,
            args.fluence_emax,
            alpha,
            epeak,
        )

        denominator = comptonized_energy_integral(
            fit_emin,
            fit_emax,
            alpha,
            epeak,
        )

        if (
            np.isfinite(fit_fluence)
            and np.isfinite(numerator)
            and np.isfinite(denominator)
            and denominator > 0
        ):
            value = (
                fit_fluence
                * numerator
                / denominator
            )
        else:
            value = np.nan

        recovered_target_fluence.append(value)

    validation["recovered_fluence"] = (
        recovered_target_fluence
    )

    validation["fluence_ratio"] = (
        validation["recovered_fluence"]
        / validation["truth_fluence"]
    )

    validation["fluence_frac_error"] = (
        validation["fluence_ratio"] - 1.0
    )

    return validation


def join_truth_and_recovered(
    truth,
    recovered,
    trigger_column,
):
    recovered_without_truth = (
        set(recovered[trigger_column])
        - set(truth[trigger_column])
    )

    if recovered_without_truth:
        raise RuntimeError(
            "Recovered events without matching truth: "
            f"{sorted(recovered_without_truth)}"
        )

    validation = truth.merge(
        recovered,
        on=trigger_column,
        how="inner",
        validate="one_to_one",
    )

    return validation


def summarize_ratio(name, values):
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    print(f"{name}  N={len(values)}")

    if len(values) == 0:
        print("  no finite values")
        return

    frac_error = values - 1.0

    print(
        f"  median ratio:           "
        f"{np.median(values):.6f}"
    )

    print(
        "  16--84 percentile:     "
        f"[{np.percentile(values, 16):.6f}, "
        f"{np.percentile(values, 84):.6f}]"
    )

    print(
        "  median abs frac error: "
        f"{np.median(np.abs(frac_error)):.6f}"
    )

    print(
        "  within 10%:            "
        f"{np.mean(np.abs(frac_error) <= 0.10):.3%}"
    )

    print(
        "  within 20%:            "
        f"{np.mean(np.abs(frac_error) <= 0.20):.3%}"
    )


def summarize_alpha(values):
    values = np.asarray(
        values,
        dtype=float,
    )

    values = values[np.isfinite(values)]

    print(f"alpha  N={len(values)}")

    if len(values) == 0:
        print("  no finite values")
        return

    print(
        f"  median fit - truth:     "
        f"{np.median(values):.6f}"
    )

    print(
        "  16--84 percentile:     "
        f"[{np.percentile(values, 16):.6f}, "
        f"{np.percentile(values, 84):.6f}]"
    )

    print(
        "  median abs error:       "
        f"{np.median(np.abs(values)):.6f}"
    )


def print_recovery_summary(validation, args):
    print()
    print("Recovery accuracy")
    print("-----------------")

    summarize_ratio(
        "T90",
        validation["t90_ratio"],
    )

    print()

    summarize_alpha(
        validation["alpha_error"],
    )

    print()

    summarize_ratio(
        "Epeak",
        validation["epeak_ratio"],
    )

    print()

    summarize_ratio(
        (
            f"Fluence "
            f"{args.fluence_emin:g}--"
            f"{args.fluence_emax:g} keV"
        ),
        validation["fluence_ratio"],
    )


def main():
    args = parse_args()

    truth = load_truth(args)
    recovered = load_recovered(args)

    validation = join_truth_and_recovered(
        truth,
        recovered,
        args.trigger_column,
    )

    validation = add_validation_quantities(
        validation,
        args,
    )

    print(
        f"Truth events loaded:       {len(truth)}"
    )
    print(
        f"Recovered events loaded:   {len(recovered)}"
    )
    print(
        f"Matched validation events: {len(validation)}"
    )

    print()
    print("Completion fractions:")

    print(
        "  recovered / truth: "
        f"{len(recovered) / len(truth):.3%}"
    )

    print(
        "  finite T90:        "
        f"{validation[args.recovered_t90_column].notna().sum()} "
        f"/ {len(validation)}"
    )

    print(
        "  finite spectra:    "
        f"{np.isfinite(validation[args.recovered_fluence_column]).sum()} "
        f"/ {len(validation)}"
    )

    print()
    print("Finite derived comparisons:")

    print(
        "  T90:       "
        f"{validation['t90_ratio'].notna().sum()}"
    )

    print(
        "  alpha:     "
        f"{validation['alpha_error'].notna().sum()}"
    )

    print(
        "  Epeak:     "
        f"{validation['epeak_ratio'].notna().sum()}"
    )

    print(
        "  fluence:   "
        f"{validation['fluence_ratio'].notna().sum()}"
    )

    print_recovery_summary(
        validation,
        args,
    )

    if args.output is not None:
        args.output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        validation.to_csv(
            args.output,
            index=False,
        )

        print()
        print(
            f"Saved validation table: {args.output}"
        )


if __name__ == "__main__":
    main()