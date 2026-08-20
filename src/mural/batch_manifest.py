"""Load and validate CSV manifests for batch burst analysis.

This module normalizes supported manifest column aliases and validates the
fields required by the batch-analysis pipeline. Additional unrecognized
columns are preserved so downstream analysis steps can consume event-specific
configuration values.
"""

from pathlib import Path
from typing import Dict

import pandas as pd


COLUMN_ALIASES: Dict[str, str] = {
    "trigger": "trigger_name",
    "trigger_name": "trigger_name",
    "trigger_number": "trigger_name",
    "name": "trigger_name",
    "bn": "trigger_name",
    "data_dir": "data_dir",
    "data_directory": "data_dir",
    "burst_dir": "data_dir",
    "path": "data_dir",

    "ra": "ra",
    "ra_deg": "ra",
    "source_ra": "ra",

    "dec": "dec",
    "dec_deg": "dec",
    "source_dec": "dec",
}


def _normalize_column_name(name: str) -> str:

    """Normalize a manifest column name to its canonical form.

    Args:
        name (str): Input column name from the CSV manifest.

    Returns:
        str: Normalized column name after whitespace, case, separator,
            and alias handling.
    """

    name = str(name).strip().lower()
    name = name.replace("-", "_")
    name = name.replace(" ", "_")
    return COLUMN_ALIASES.get(name, name)


def load_burst_manifest(path) -> pd.DataFrame:

    """Load and validate a burst-analysis CSV manifest.

    Args:
        path (str or pathlib.Path): Path to the CSV manifest.

    Returns:
        pandas.DataFrame: Normalized manifest with validated trigger names,
            optional data directories, and optional source coordinates.
            Additional columns are preserved for downstream analysis steps.

    Raises:
        FileNotFoundError: If the manifest file does not exist.
        ValueError: If the manifest is empty, lacks a trigger column, or
            contains invalid required or optional values.

    Notes:
        Supported aliases are normalized through ``COLUMN_ALIASES``. Columns
        not listed there are retained unchanged after basic name normalization,
        allowing downstream batch code to consume additional per-event fields.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Burst manifest not found: {path}")

    table = pd.read_csv(path, comment="#")

    if table.empty:
        raise ValueError(f"Burst manifest is empty: {path}")

    # Normalize known aliases while preserving additional manifest columns for
    # downstream batch-specific configuration such as per-event time windows.
    table = table.rename(columns={
        column: _normalize_column_name(column)
        for column in table.columns
    })

    if "trigger_name" not in table.columns:
        raise ValueError(
            "Burst manifest must contain a trigger column. "
            "Accepted names include: trigger_name, trigger, trigger_number, name, bn."
        )

    table["trigger_name"] = table["trigger_name"].astype(str).str.strip()

    # Validate explicitly supplied data directories while leaving the column
    # optional for manifests that rely on the standard burst-data location.
    if "data_dir" in table.columns:
        bad_data_dirs = (
            table["data_dir"].isna()
            | (table["data_dir"].astype(str).str.strip() == "")
        )

        if bad_data_dirs.any():
            bad_rows = table.index[bad_data_dirs].tolist()
            raise ValueError(
                f"Burst manifest contains empty data directories at rows: {bad_rows}"
            )

        table["data_dir"] = table["data_dir"].astype(str).str.strip()

    bad_triggers = table["trigger_name"].isna() | (table["trigger_name"] == "")
    if bad_triggers.any():
        bad_rows = table.index[bad_triggers].tolist()
        raise ValueError(f"Burst manifest contains empty trigger names at rows: {bad_rows}")

    # Convert optional source coordinates to numeric values here so invalid
    # localization entries fail before detector selection begins downstream.
    if "ra" in table.columns:
        table["ra"] = pd.to_numeric(table["ra"], errors="coerce")

    if "dec" in table.columns:
        table["dec"] = pd.to_numeric(table["dec"], errors="coerce")

    if "ra" in table.columns and table["ra"].isna().any():
        bad_rows = table.index[table["ra"].isna()].tolist()
        raise ValueError(f"Burst manifest contains invalid RA values at rows: {bad_rows}")

    if "dec" in table.columns and table["dec"].isna().any():
        bad_rows = table.index[table["dec"].isna()].tolist()
        raise ValueError(f"Burst manifest contains invalid Dec values at rows: {bad_rows}")

    return table