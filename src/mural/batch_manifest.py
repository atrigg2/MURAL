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
    "burstname": "trigger_name",
    "burst_name": "trigger_name",

    "eventmet": "event_met",
    "event_met": "event_met",
    "met": "event_met",

    "eventutc": "event_utc",
    "event_utc": "event_utc",

    "bb_dur": "bb_dur",
    "det": "det",

    "mostprobablesource": "most_probable_source",
    "most_probable_source": "most_probable_source",

    "other_detection": "other_detection",

    "parent_trigger": "parent_trigger_name",
    "parenttrigger": "parent_trigger_name",
    "parent_trigger_name": "parent_trigger_name",
    "parenttriggername": "parent_trigger_name",
    "parent_data_dir": "parent_data_dir",
    "parentdatadir": "parent_data_dir",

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
        (str): Normalized column name after whitespace, case, separator,
            and alias handling.
    """

    name = str(name).strip().lower()
    name = name.replace("-", "_")
    name = name.replace(" ", "_")
    return COLUMN_ALIASES.get(name, name)


def load_burst_manifest(path) -> pd.DataFrame:

    """Load and validate a burst-analysis CSV manifest.

    Args:
        path (str or pathlib.Path): CSV manifest path.

    Returns:
        (:class:`~pandas.DataFrame`): Normalized manifest. Trigger identifiers
            retain leading zeros, EventMET is numeric, and a trailing asterisk
            in EventMET is recorded as a saturation flag.

    Raises:
        FileNotFoundError: If the manifest does not exist.
        ValueError: If the manifest is empty, neither identifier column is
            present, a row lacks both identifiers, or supplied MET/coordinate
            values cannot be converted to numbers.

    Note:
        Each row must identify an event by a trigger name or EventMET.
        Known column aliases are normalized, while additional columns are
        retained for downstream use. Optional RA and Dec values are converted
        to numeric values; coordinate bounds are not checked here.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Burst manifest not found: {path}")

    # Read the header first so identifier/time columns can be preserved as text.
    # This prevents trigger names such as 080822529 from losing leading zeros
    # during pandas dtype inference.
    header = pd.read_csv(path, comment="#", nrows=0)

    string_columns = {}
    for column in header.columns:
        normalized = _normalize_column_name(column)

        if normalized in {
            "trigger_name",
            "parent_trigger_name",
            "event_met",
            "event_utc",
        }:
            string_columns[column] = "string"

    table = pd.read_csv(
        path,
        comment="#",
        dtype=string_columns,
    )

    if table.empty:
        raise ValueError(f"Burst manifest is empty: {path}")

    # Normalize known aliases while preserving additional manifest columns for
    # downstream batch-specific configuration such as per-event time windows.
    table = table.rename(columns={
        column: _normalize_column_name(column)
        for column in table.columns
    })

    if (
        "trigger_name" not in table.columns
        and "event_met" not in table.columns
    ):
        raise ValueError(
            "Burst manifest must contain either a trigger column or an EventMET column."
        )

    # Trigger names are optional for catalog events because untriggered SGR
    # bursts do not have their own GBM trigger identifier.
    if "trigger_name" in table.columns:
        trigger_names = table["trigger_name"].astype("string").str.strip()
        table["trigger_name"] = trigger_names.mask(trigger_names == "")
    if "parent_trigger_name" in table.columns:
        parents = table["parent_trigger_name"].astype("string").str.strip()
        table["parent_trigger_name"] = parents.mask(parents == "")

    # EventMET is the event-level time identifier for catalog-driven analysis.
    # The catalog uses a trailing '*' to mark saturated events, so preserve
    # that information separately before converting MET to numeric.
    if "event_met" in table.columns:
        event_met_text = table["event_met"].astype("string").str.strip()

        table["saturated"] = (
            event_met_text
            .str.endswith("*")
            .fillna(False)
        )

        event_met_text = event_met_text.str.replace(
            r"\*$",
            "",
            regex=True,
        )

        event_met = pd.to_numeric(
            event_met_text,
            errors="coerce",
        )

        bad_met = event_met.isna()
        if bad_met.any():
            bad_rows = table.index[bad_met].tolist()
            bad_values = table.loc[bad_met, "event_met"].tolist()
            raise ValueError(
                "Burst manifest contains invalid EventMET values "
                f"at rows {bad_rows}: {bad_values}"
            )

        table["event_met"] = event_met

    # Every manifest row must identify an event by either a trigger name or
    # EventMET. Catalog events may legitimately lack a trigger name.
    has_trigger = (
        table["trigger_name"].notna()
        if "trigger_name" in table.columns
        else pd.Series(False, index=table.index)
    )

    has_event_met = (
        table["event_met"].notna()
        if "event_met" in table.columns
        else pd.Series(False, index=table.index)
    )

    bad_events = ~(has_trigger | has_event_met)
    if bad_events.any():
        bad_rows = table.index[bad_events].tolist()
        raise ValueError(
            "Burst manifest contains rows with neither a trigger name "
            f"nor EventMET: {bad_rows}"
        )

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
