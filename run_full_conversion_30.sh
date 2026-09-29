#!/usr/bin/env bash

set -u

ROOT="$HOME/SGR_catalog/GitRepo/SGR_catalog_validation"

EVENTS="/gbmligo/data/injection/version2.3.0_with_drm/O3_catalog/foreground/events"

OUT="$ROOT/OUT_DIR"
SUFFIX="BG_FLANK_FULL"
NPROC=30

STAGE="$OUT/.full_conversion_stage"
LOGROOT="$OUT/full_conversion_logs"
STATUS="$LOGROOT/status"

mkdir -p "$OUT" "$STAGE" "$LOGROOT" "$STATUS"

cd "$ROOT" || exit 1

# Prevent each converter process from spawning additional BLAS/OpenMP
# worker threads. Parallelism is controlled by xargs -P below.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo $$ > "$OUT/full_conversion_30.pid"

echo "============================================================"
echo "Full simulation conversion"
echo "Started: $(date)"
echo "Events root: $EVENTS"
echo "Output root: $OUT"
echo "Suffix: $SUFFIX"
echo "Parallel processes: $NPROC"
echo "PID: $$"
echo "============================================================"

find "$EVENTS/ini" \
    -maxdepth 1 \
    -type f \
    -name '*.ini' \
    -printf '%f\n' \
    | sed 's/\.ini$//' \
    | sort \
    > "$LOGROOT/all_ids.txt"

TOTAL=$(wc -l < "$LOGROOT/all_ids.txt")

echo "Simulation INIs found: $TOTAL"
echo

export ROOT EVENTS OUT SUFFIX STAGE LOGROOT STATUS

xargs -r -n 1 -P "$NPROC" \
    bash -c '
        id="$1"

        final="$OUT/SIM${id}_${SUFFIX}"
        stage="$STAGE/$id"
        src="$stage/SIM${id}_${SUFFIX}"

        log="$LOGROOT/SIM${id}.log"
        status="$STATUS/${id}.tsv"

        # A complete existing conversion is safe to skip.
        if [[ -f "$final/tte_conversion_summary.json" ]]; then
            printf "%s\texisting\n" "$id" > "$status"
            exit 0
        fi

        # Do not overwrite a partial/conflicting final directory.
        if [[ -e "$final" ]]; then
            printf "%s\tconflict_existing_partial\n" "$id" > "$status"
            exit 0
        fi

        # Remove only this simulation ID'\''s private staging directory.
        rm -rf "$stage"
        mkdir -p "$stage"

        echo "SIM${id} started: $(date)" > "$log"

        python -u validation/convert_sim_folder_to_tte.py \
            --events-root "$EVENTS" \
            --output-root "$stage" \
            --ids "$id" \
            --output-suffix "$SUFFIX" \
            >> "$log" 2>&1

        rc=$?

        echo >> "$log"
        echo "Converter exit status: $rc" >> "$log"
        echo "SIM${id} finished: $(date)" >> "$log"

        # Successful conversion: move completed event atomically
        # into the requested OUT_DIR.
        if [[ -f "$src/tte_conversion_summary.json" ]]; then

            mv "$src" "$final"

            printf "%s\tsuccess\n" "$id" > "$status"

            rm -rf "$stage"

        elif [[ -f "$stage/earth_occulted_simulations.txt" ]] \
            && grep -q "^SIM${id}[[:space:]]" \
                "$stage/earth_occulted_simulations.txt"
        then

            printf "%s\tearth_occulted\n" "$id" > "$status"

            rm -rf "$stage"

        else

            printf "%s\tfailed_rc_%s\n" "$id" "$rc" > "$status"

            # Keep failed staging material for diagnosis.

        fi

        # Never stop xargs because one simulation failed.
        exit 0
    ' _ \
    < "$LOGROOT/all_ids.txt"

{
    printf "simulation_id\tstatus\n"

    find "$STATUS" \
        -maxdepth 1 \
        -type f \
        -name '*.tsv' \
        -exec cat {} + \
        | sort
} > "$LOGROOT/conversion_status.tsv"

echo
echo "============================================================"
echo "Conversion workers finished"
echo "Finished: $(date)"
echo
echo "Status counts:"
awk -F '\t' '
    NR > 1 {
        count[$2]++
    }
    END {
        for (status in count) {
            printf "  %-28s %d\n", status, count[status]
        }
    }
' "$LOGROOT/conversion_status.tsv"

echo
echo "Detailed status:"
echo "$LOGROOT/conversion_status.tsv"
echo
echo "Per-event logs:"
echo "$LOGROOT/"
echo "============================================================"
