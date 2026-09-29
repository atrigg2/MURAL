#!/usr/bin/env bash
set -u

ROOT="$HOME/SGR_catalog/GitRepo/SGR_catalog_validation"
EVENTS="/gbmligo/data/injection/version2.3.0_with_drm/O3_catalog/foreground/events"
RUN_ROOT="$ROOT/OUT_DIR/background_flank_validation_20260813/sample10_full_20260813"
ANSWERS="$ROOT/OUT_DIR/test_10_batch_answers.txt"
SUFFIX="BG_FLANK_SAMPLE10"

cd "$ROOT" || exit 1

if [[ -e "$RUN_ROOT/.started" ]]; then
    echo "ERROR: run directory already contains a started job:"
    echo "$RUN_ROOT"
    exit 1
fi

mkdir -p "$RUN_ROOT"
touch "$RUN_ROOT/.started"
echo $$ > "$RUN_ROOT/job.pid"

cp "$ANSWERS" "$RUN_ROOT/full_analysis_answers.txt"

export PYTHONUNBUFFERED=1

echo "============================================================"
echo "Random-10 MGF validation"
echo "Started: $(date)"
echo "Run root: $RUN_ROOT"
echo "============================================================"

# Generate a reproducible randomized candidate order.
# Exclude the two bursts already tested manually.
python - "$EVENTS/ini" "$RUN_ROOT/candidate_ids.txt" <<'PY'
from pathlib import Path
import random
import sys

ini_dir = Path(sys.argv[1])
out = Path(sys.argv[2])

exclude = {"03870001", "03350001"}

ids = sorted(
    p.stem
    for p in ini_dir.glob("*.ini")
    if p.stem.isdigit() and p.stem not in exclude
)

rng = random.Random(20260813)
rng.shuffle(ids)

out.write_text("\n".join(ids) + "\n")

print(f"Available candidates: {len(ids)}")
print("Random seed: 20260813")
PY

: > "$RUN_ROOT/attempted_ids.txt"
: > "$RUN_ROOT/successful_ids.txt"
: > "$RUN_ROOT/conversion.log"

echo
echo "Beginning conversions..."

while IFS= read -r SIMID; do
    SUCCESS_COUNT=$(wc -l < "$RUN_ROOT/successful_ids.txt")

    if (( SUCCESS_COUNT >= 10 )); then
        break
    fi

    echo "$SIMID" >> "$RUN_ROOT/attempted_ids.txt"

    echo
    echo "============================================================"
    echo "Converting SIM${SIMID}"
    echo "Current successful conversions: ${SUCCESS_COUNT}/10"
    echo "Time: $(date)"
    echo "============================================================"

    python -u validation/convert_sim_folder_to_tte.py \
        --events-root "$EVENTS" \
        --output-root "$RUN_ROOT" \
        --ids "$SIMID" \
        --output-suffix "$SUFFIX" \
        2>&1 | tee -a "$RUN_ROOT/conversion.log"

    SUMMARY="$RUN_ROOT/SIM${SIMID}_${SUFFIX}/tte_conversion_summary.json"

    if [[ -f "$SUMMARY" ]]; then
        echo "$SIMID" >> "$RUN_ROOT/successful_ids.txt"
        echo "SIM${SIMID}: conversion SUCCESS"
    else
        echo "SIM${SIMID}: conversion did not produce a successful summary; moving on."
    fi

done < "$RUN_ROOT/candidate_ids.txt"

SUCCESS_COUNT=$(wc -l < "$RUN_ROOT/successful_ids.txt")

if (( SUCCESS_COUNT < 10 )); then
    echo "ERROR: only ${SUCCESS_COUNT} successful conversions were obtained."
    exit 2
fi

echo
echo "Successful random sample:"
cat "$RUN_ROOT/successful_ids.txt"

# Build analysis manifest directly from each conversion summary.
python - "$RUN_ROOT" "$SUFFIX" <<'PY'
from pathlib import Path
import csv
import json
import sys

root = Path(sys.argv[1]).resolve()
suffix = sys.argv[2]

ids = [
    line.strip()
    for line in (root / "successful_ids.txt").read_text().splitlines()
    if line.strip()
]

rows = []

for simid in ids:
    sim_root = root / f"SIM{simid}_{suffix}"
    summary_path = sim_root / "tte_conversion_summary.json"

    d = json.loads(summary_path.read_text())

    src_start = float(d["source_timing"]["start"])
    src_stop = float(d["source_timing"]["stop"])
    tte_start = float(d["background_simulation"]["start"])
    tte_stop = float(d["background_simulation"]["stop"])

    rows.append({
        "trigger_name": f"GRB{simid}",
        "data_dir": str((sim_root / "data").resolve()),
        "source_start": src_start - 0.5,
        "source_stop": src_stop + 0.5,
        "background_start": tte_start + 1.0,
        "background_stop": tte_stop - 1.0,
    })

manifest = root / "sample10_full_manifest.csv"

with manifest.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "trigger_name",
            "data_dir",
            "source_start",
            "source_stop",
            "background_start",
            "background_stop",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"Wrote manifest: {manifest}")
print()
print(manifest.read_text())
PY

MANIFEST="$RUN_ROOT/sample10_full_manifest.csv"

echo
echo "============================================================"
echo "Starting full batch analysis"
echo "Time: $(date)"
echo "============================================================"

python -u MGF_package/main.py \
    -f "$MANIFEST" \
    < "$RUN_ROOT/full_analysis_answers.txt" \
    2>&1 | tee "$RUN_ROOT/analysis.log"

ANALYSIS_STATUS=${PIPESTATUS[0]}

echo
echo "Analysis exit status: $ANALYSIS_STATUS"

# Collect conversion truth/INI metadata and recovered batch results into
# one flat inventory without assuming which field is authoritative truth.
python - "$RUN_ROOT" "$SUFFIX" <<'PY'
from pathlib import Path
import json
import sys

import pandas as pd

root = Path(sys.argv[1]).resolve()
suffix = sys.argv[2]

ids = [
    line.strip()
    for line in (root / "successful_ids.txt").read_text().splitlines()
    if line.strip()
]

records = []

for simid in ids:
    summary_path = (
        root
        / f"SIM{simid}_{suffix}"
        / "tte_conversion_summary.json"
    )

    d = json.loads(summary_path.read_text())

    rec = {
        "simulation_id": simid,
        "trigger_name": f"GRB{simid}",
    }

    for key, value in d.get("source_timing", {}).items():
        rec[f"source_timing.{key}"] = value

    for key, value in d.get("background_simulation", {}).items():
        if isinstance(value, (dict, list)):
            rec[f"background_simulation.{key}"] = json.dumps(value)
        else:
            rec[f"background_simulation.{key}"] = value

    for key, value in d.get("truth", {}).items():
        if isinstance(value, (dict, list)):
            rec[f"truth.{key}"] = json.dumps(value)
        else:
            rec[f"truth.{key}"] = value

    for key, value in d.get("ini_values", {}).items():
        if isinstance(value, (dict, list)):
            rec[f"ini.{key}"] = json.dumps(value)
        else:
            rec[f"ini.{key}"] = value

    records.append(rec)

truth = pd.DataFrame(records)

result_files = list(root.rglob("batch_results.csv"))

if result_files:
    results_path = max(result_files, key=lambda p: p.stat().st_mtime)
    results = pd.read_csv(results_path, dtype={"trigger_name": str})

    results = results.rename(
        columns={
            c: f"result.{c}"
            for c in results.columns
            if c != "trigger_name"
        }
    )

    merged = truth.merge(
        results,
        on="trigger_name",
        how="left",
    )
else:
    results_path = None
    merged = truth

out = root / "sample10_truth_results_inventory.csv"
merged.to_csv(out, index=False)

print(f"Wrote: {out}")

if results_path is not None:
    print(f"Batch results source: {results_path}")
else:
    print("No batch_results.csv found.")

truth_columns = [
    c for c in merged.columns
    if c.startswith("truth.") or c.startswith("ini.")
]

(root / "available_truth_columns.txt").write_text(
    "\n".join(truth_columns) + "\n"
)

print("Wrote available_truth_columns.txt")
PY

echo
echo "============================================================"
echo "JOB FINISHED"
echo "Finished: $(date)"
echo "Analysis exit status: $ANALYSIS_STATUS"
echo "============================================================"

exit "$ANALYSIS_STATUS"
