from pathlib import Path
from typing import Dict

import pandas as pd


COLUMN_ALIASES: Dict[str, str] = {
    "trigger": "trigger_name",
    "trigger_name": "trigger_name",
    "trigger_number": "trigger_name",
    "name": "trigger_name",
    "bn": "trigger_name",

    "ra": "ra",
    "ra_deg": "ra",
    "source_ra": "ra",

    "dec": "dec",
    "dec_deg": "dec",
    "source_dec": "dec",
}


def _normalize_column_name(name: str) -> str:
    name = str(name).strip().lower()
    name = name.replace("-", "_")
    name = name.replace(" ", "_")
    return COLUMN_ALIASES.get(name, name)


def load_burst_manifest(path) -> pd.DataFrame:
    """
    Load and validate a user-provided burst CSV manifest.

    Required column:
      trigger_name

    Optional columns:
      ra
      dec

    Example:
      trigger_name,ra,dec
      260313500,246.624,10.896
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Burst manifest not found: {path}")

    table = pd.read_csv(path, comment="#")

    if table.empty:
        raise ValueError(f"Burst manifest is empty: {path}")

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

    bad_triggers = table["trigger_name"].isna() | (table["trigger_name"] == "")
    if bad_triggers.any():
        bad_rows = table.index[bad_triggers].tolist()
        raise ValueError(f"Burst manifest contains empty trigger names at rows: {bad_rows}")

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