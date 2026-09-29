#!/usr/bin/env python3

"""
Create population-weighted validation histograms and summary statistics.

The script:

1. Reads a validation CSV produced by validate_simulations.py.
2. Reads simulation population weights and injected fluence from
   filtered_simulation_foreground_sample.npz.
3. Matches validation events to the NPZ using sim_id.
4. Applies an injected GRB fluence cut.
5. Computes recovered/truth ratios for:
       T90
       alpha
       Epeak
       50--300 keV fluence
6. Restricts displayed/statistical ratios to a configurable range.
7. Produces weighted histograms.
8. Prints weighted recovery statistics.
9. Saves the statistics to a CSV.

Example
-------

python validation/plot_weighted_validation.py \
    --validation OUT_DIR_BG300/validation_bg300_20260817.csv \
    --population-npz /gbmligo/data/injection/version2.3.0/O3_catalog/filtered_results/filtered_simulation_foreground_sample.npz \
    --fluence-cut 1e-7 \
    --output-dir OUT_DIR_BG300/validation_weighted_fluencecut_1e-7
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

# Required for running on a headless server.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_POPULATION_NPZ = Path(
    "/gbmligo/data/injection/version2.3.0/O3_catalog/"
    "filtered_results/filtered_simulation_foreground_sample.npz"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create fluence-selected, population-weighted validation "
            "histograms and recovery statistics."
        )
    )

    parser.add_argument(
        "--validation",
        type=Path,
        required=True,
        help="Validation CSV produced by validate_simulations.py.",
    )

    parser.add_argument(
        "--population-npz",
        type=Path,
        default=DEFAULT_POPULATION_NPZ,
        help=(
            "Population NPZ containing sim_id, weight, and grb_flnc. "
            f"Default: {DEFAULT_POPULATION_NPZ}"
        ),
    )

    parser.add_argument(
        "--fluence-cut",
        type=float,
        default=1.0e-7,
        help=(
            "Minimum injected grb_flnc retained in the validation sample. "
            "Default: 1e-7."
        ),
    )

    parser.add_argument(
        "--ratio-min",
        type=float,
        default=0.0,
        help="Minimum recovered/truth ratio displayed. Default: 0.",
    )

    parser.add_argument(
        "--ratio-max",
        type=float,
        default=2.5,
        help="Maximum recovered/truth ratio displayed. Default: 2.5.",
    )

    parser.add_argument(
        "--bins",
        type=int,
        default=60,
        help="Number of histogram bins. Default: 60.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where plots and summary CSV are written.",
    )

    return parser.parse_args()


def require_columns(
    frame: pd.DataFrame,
    columns: list[str],
    source: str,
) -> None:
    missing = [
        column
        for column in columns
        if column not in frame.columns
    ]

    if missing:
        raise KeyError(
            f"{source} is missing required columns: "
            + ", ".join(missing)
        )


def load_population(npz_path: Path) -> pd.DataFrame:
    """
    Load one weight and one injected fluence per simulation.

    The foreground NPZ can contain multiple rows per sim_id because different
    event_id values may refer to multiple foreground realizations. We require
    weight and grb_flnc to be identical within each sim_id before collapsing
    to one row per simulation.
    """
    archive = np.load(npz_path, allow_pickle=True)

    required = {
        "sim_id",
        "weight",
        "grb_flnc",
    }

    missing = required - set(archive.files)

    if missing:
        raise KeyError(
            f"{npz_path} is missing required arrays: "
            + ", ".join(sorted(missing))
        )

    population = pd.DataFrame(
        {
            "sim_id": archive["sim_id"].astype(int),
            "weight": archive["weight"].astype(float),
            "grb_flnc": archive["grb_flnc"].astype(float),
        }
    )

    consistency = (
        population.groupby("sim_id")
        .agg(
            weight_nunique=("weight", "nunique"),
            fluence_nunique=("grb_flnc", "nunique"),
            weight=("weight", "first"),
            grb_flnc=("grb_flnc", "first"),
        )
        .reset_index()
    )

    inconsistent_weight = consistency[
        consistency["weight_nunique"] > 1
    ]

    inconsistent_fluence = consistency[
        consistency["fluence_nunique"] > 1
    ]

    if not inconsistent_weight.empty:
        raise ValueError(
            f"{len(inconsistent_weight)} sim_id values contain "
            "multiple different weights."
        )

    if not inconsistent_fluence.empty:
        raise ValueError(
            f"{len(inconsistent_fluence)} sim_id values contain "
            "multiple different grb_flnc values."
        )

    return consistency[
        [
            "sim_id",
            "weight",
            "grb_flnc",
        ]
    ].copy()


def trigger_to_sim_id(trigger_name: pd.Series) -> pd.Series:
    """
    Convert names such as SIM00001001 into integer sim_id=1001.
    """
    cleaned = (
        trigger_name.astype(str)
        .str.strip()
        .str.replace("SIM", "", regex=False)
    )

    return pd.to_numeric(
        cleaned,
        errors="raise",
    ).astype(int)


def load_validation(
    validation_path: Path,
    population: pd.DataFrame,
) -> pd.DataFrame:
    validation = pd.read_csv(validation_path)

    required_columns = [
        "trigger_name",
        "truth_t90",
        "t90_duration",
        "truth_alpha",
        "time_integrated_index_value",
        "truth_epeak",
        "time_integrated_epeak_value",
        "fluence_ratio",
    ]

    require_columns(
        validation,
        required_columns,
        str(validation_path),
    )

    validation["sim_id"] = trigger_to_sim_id(
        validation["trigger_name"]
    )

    merged = validation.merge(
        population,
        on="sim_id",
        how="left",
        validate="many_to_one",
    )

    missing_weight = merged["weight"].isna()

    if missing_weight.any():
        examples = (
            merged.loc[
                missing_weight,
                "trigger_name",
            ]
            .head(10)
            .tolist()
        )

        raise ValueError(
            f"{missing_weight.sum()} validation events have no "
            f"population weight. Examples: {examples}"
        )

    missing_fluence = merged["grb_flnc"].isna()

    if missing_fluence.any():
        raise ValueError(
            f"{missing_fluence.sum()} validation events have no "
            "injected grb_flnc."
        )

    return merged


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantiles: list[float] | np.ndarray,
) -> np.ndarray:
    """
    Calculate weighted quantiles.

    Quantiles must be between 0 and 1.
    """
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    quantiles = np.asarray(quantiles, dtype=float)

    if values.size == 0:
        return np.full(
            quantiles.shape,
            np.nan,
            dtype=float,
        )

    if values.size != weights.size:
        raise ValueError(
            "values and weights must have the same length."
        )

    if np.any(weights < 0.0):
        raise ValueError(
            "Weights must be non-negative."
        )

    positive = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights > 0.0)
    )

    values = values[positive]
    weights = weights[positive]

    if values.size == 0:
        return np.full(
            quantiles.shape,
            np.nan,
            dtype=float,
        )

    order = np.argsort(values)

    values = values[order]
    weights = weights[order]

    cumulative_weight = np.cumsum(weights)
    cumulative_weight /= cumulative_weight[-1]

    return np.interp(
        quantiles,
        cumulative_weight,
        values,
    )


def weighted_fraction(
    mask: np.ndarray,
    weights: np.ndarray,
) -> float:
    mask = np.asarray(mask, dtype=bool)
    weights = np.asarray(weights, dtype=float)

    total = float(weights.sum())

    if total <= 0.0:
        return np.nan

    return float(
        weights[mask].sum() / total
    )


def prepare_ratios(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()

    frame["t90_ratio_plot"] = (
        pd.to_numeric(
            frame["t90_duration"],
            errors="coerce",
        )
        / pd.to_numeric(
            frame["truth_t90"],
            errors="coerce",
        )
    )

    frame["alpha_ratio_plot"] = (
        pd.to_numeric(
            frame["time_integrated_index_value"],
            errors="coerce",
        )
        / pd.to_numeric(
            frame["truth_alpha"],
            errors="coerce",
        )
    )

    frame["epeak_ratio_plot"] = (
        pd.to_numeric(
            frame["time_integrated_epeak_value"],
            errors="coerce",
        )
        / pd.to_numeric(
            frame["truth_epeak"],
            errors="coerce",
        )
    )

    frame["fluence_ratio_plot"] = pd.to_numeric(
        frame["fluence_ratio"],
        errors="coerce",
    )

    return frame


def analyze_parameter(
    frame: pd.DataFrame,
    name: str,
    ratio_column: str,
    filename: str,
    ratio_min: float,
    ratio_max: float,
    bins: int,
    output_dir: Path,
    fluence_cut: float,
) -> dict[str, float | int | str]:
    values = pd.to_numeric(
        frame[ratio_column],
        errors="coerce",
    ).to_numpy(dtype=float)

    weights = pd.to_numeric(
        frame["weight"],
        errors="coerce",
    ).to_numpy(dtype=float)

    finite = (
        np.isfinite(values)
        & np.isfinite(weights)
        & (weights >= 0.0)
    )

    values = values[finite]
    weights = weights[finite]

    below = values < ratio_min
    above = values > ratio_max

    in_range = (
        (values >= ratio_min)
        & (values <= ratio_max)
    )

    plotted_values = values[in_range]
    plotted_weights = weights[in_range]

    if plotted_values.size == 0:
        raise RuntimeError(
            f"No {name} values remain inside "
            f"{ratio_min}--{ratio_max}."
        )

    if plotted_weights.sum() <= 0.0:
        raise RuntimeError(
            f"{name} has zero total weight inside the "
            "displayed ratio range."
        )

    q16, median, q84 = weighted_quantile(
        plotted_values,
        plotted_weights,
        [0.16, 0.50, 0.84],
    )

    absolute_fractional_error = np.abs(
        plotted_values - 1.0
    )

    median_absolute_fractional_error = (
        weighted_quantile(
            absolute_fractional_error,
            plotted_weights,
            [0.50],
        )[0]
    )

    within_10 = weighted_fraction(
        absolute_fractional_error <= 0.10,
        plotted_weights,
    )

    within_20 = weighted_fraction(
        absolute_fractional_error <= 0.20,
        plotted_weights,
    )

    output_path = output_dir / filename

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        plotted_values,
        bins=bins,
        range=(ratio_min, ratio_max),
        weights=plotted_weights,
    )

    plt.axvline(
        1.0,
        linestyle="--",
    )

    plt.xlabel(
        "Recovered / Truth"
    )

    plt.ylabel(
        "Weighted number of events"
    )

    plt.title(
        f"{name} recovered / truth\n"
        f"Injected fluence >= {fluence_cut:.1e}"
    )

    plt.xlim(
        ratio_min,
        ratio_max,
    )

    plt.tight_layout()

    plt.savefig(
        output_path,
        dpi=150,
    )

    plt.close()

    result = {
        "parameter": name,
        "fluence_cut": fluence_cut,
        "ratio_min": ratio_min,
        "ratio_max": ratio_max,
        "finite_events": int(len(values)),
        "plotted_events": int(len(plotted_values)),
        "finite_weight": float(weights.sum()),
        "plotted_weight": float(
            plotted_weights.sum()
        ),
        "omitted_below_events": int(
            below.sum()
        ),
        "omitted_below_weight": float(
            weights[below].sum()
        ),
        "omitted_above_events": int(
            above.sum()
        ),
        "omitted_above_weight": float(
            weights[above].sum()
        ),
        "weighted_median_ratio": float(
            median
        ),
        "weighted_percentile_16": float(
            q16
        ),
        "weighted_percentile_84": float(
            q84
        ),
        "weighted_median_abs_frac_error": float(
            median_absolute_fractional_error
        ),
        "weighted_within_10_percent": float(
            within_10
        ),
        "weighted_within_20_percent": float(
            within_20
        ),
        "plot": str(output_path),
    }

    return result


def print_result(
    result: dict[str, float | int | str],
) -> None:
    print()
    print(result["parameter"])

    print(
        "  finite after fluence cut: "
        f"{result['finite_events']}"
    )

    print(
        "  plotted N:                "
        f"{result['plotted_events']}"
    )

    print(
        "  finite weight:            "
        f"{result['finite_weight']:.6f}"
    )

    print(
        "  plotted weight:           "
        f"{result['plotted_weight']:.6f}"
    )

    print(
        "  omitted below range:      "
        f"{result['omitted_below_events']} events, "
        f"weight={result['omitted_below_weight']:.6f}"
    )

    print(
        "  omitted above range:      "
        f"{result['omitted_above_events']} events, "
        f"weight={result['omitted_above_weight']:.6f}"
    )

    print(
        "  weighted median ratio:    "
        f"{result['weighted_median_ratio']:.6f}"
    )

    print(
        "  weighted 16--84 pct:      "
        f"[{result['weighted_percentile_16']:.6f}, "
        f"{result['weighted_percentile_84']:.6f}]"
    )

    print(
        "  weighted median abs frac: "
        f"{result['weighted_median_abs_frac_error']:.6f}"
    )

    print(
        "  weighted within 10%:      "
        f"{100.0 * result['weighted_within_10_percent']:.3f}%"
    )

    print(
        "  weighted within 20%:      "
        f"{100.0 * result['weighted_within_20_percent']:.3f}%"
    )

    print(
        "  saved:                    "
        f"{result['plot']}"
    )


def main() -> None:
    args = parse_args()

    if args.fluence_cut < 0.0:
        raise ValueError(
            "--fluence-cut cannot be negative."
        )

    if args.ratio_max <= args.ratio_min:
        raise ValueError(
            "--ratio-max must exceed --ratio-min."
        )

    if args.bins <= 0:
        raise ValueError(
            "--bins must be positive."
        )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    population = load_population(
        args.population_npz
    )

    validation = load_validation(
        args.validation,
        population,
    )

    total_events = len(validation)
    total_weight = float(
        validation["weight"].sum()
    )

    selected = validation[
        validation["grb_flnc"]
        >= args.fluence_cut
    ].copy()

    selected_weight = float(
        selected["weight"].sum()
    )

    selected = prepare_ratios(
        selected
    )

    print(
        f"Validation events before fluence cut: "
        f"{total_events}"
    )

    print(
        f"Validation weight before fluence cut: "
        f"{total_weight:.6f}"
    )

    print(
        f"Injected fluence cut: "
        f"grb_flnc >= {args.fluence_cut:.6e}"
    )

    print(
        f"Events after fluence cut: "
        f"{len(selected)}"
    )

    print(
        f"Weight after fluence cut: "
        f"{selected_weight:.6f}"
    )

    print(
        f"Fraction of events retained: "
        f"{len(selected) / total_events:.3%}"
    )

    print(
        f"Fraction of weight retained: "
        f"{selected_weight / total_weight:.3%}"
    )

    parameters = [
        (
            "T90",
            "t90_ratio_plot",
            "t90_ratio_weighted.png",
        ),
        (
            "Alpha",
            "alpha_ratio_plot",
            "alpha_ratio_weighted.png",
        ),
        (
            "Epeak",
            "epeak_ratio_plot",
            "epeak_ratio_weighted.png",
        ),
        (
            "Fluence 50--300 keV",
            "fluence_ratio_plot",
            "fluence_50_300_ratio_weighted.png",
        ),
    ]

    results = []

    for name, column, filename in parameters:
        result = analyze_parameter(
            frame=selected,
            name=name,
            ratio_column=column,
            filename=filename,
            ratio_min=args.ratio_min,
            ratio_max=args.ratio_max,
            bins=args.bins,
            output_dir=args.output_dir,
            fluence_cut=args.fluence_cut,
        )

        results.append(result)

        print_result(result)

    summary = pd.DataFrame(
        results
    )

    summary_path = (
        args.output_dir
        / "weighted_validation_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print()
    print(
        f"Saved summary table: "
        f"{summary_path}"
    )


if __name__ == "__main__":
    main()