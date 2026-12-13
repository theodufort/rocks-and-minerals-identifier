#!/usr/bin/env bash
# Run training experiments one after another, then evaluate each and record it in experiments/.
#
#   scripts/run_queue.sh QUEUE_FILE
#
# QUEUE_FILE has one run per line: "<run-name> <extra train options...>". Blank lines and
# lines starting with # are skipped. A run whose runs/<name>/history.json already exists is
# skipped, so the queue can be restarted. A failed run is logged and the queue moves on.
# Progress goes to runs/queue.log ("start", "ok" or "failed <code>" per run, then "queue done").
set -uo pipefail
cd "$(dirname "$0")/.."

QUEUE="$1"
export HF_HOME="${HF_HOME:-$PWD/data/hf-home}"
LOG=runs/queue.log
mkdir -p runs

while read -r name opts; do
    [[ -z "$name" || "$name" == \#* ]] && continue
    if [[ -f "runs/$name/history.json" ]]; then
        echo "$(date -Is) $name skipped (already done)" >> "$LOG"
        continue
    fi
    echo "$(date -Is) $name start: $opts" >> "$LOG"
    # shellcheck disable=SC2086  # opts is a list of options
    uv run --no-sync accelerate launch --config_file configs/accelerate_3gpu.yaml \
        -m mineral_id.cli train --run-name "$name" $opts 2>&1 | tee "runs/$name.log"
    code=${PIPESTATUS[0]}
    if [[ $code -ne 0 ]]; then
        echo "$(date -Is) $name failed $code" >> "$LOG"
        continue
    fi
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync mineral-id evaluate "runs/$name/best" \
        > "runs/$name.metrics.log" 2>&1 || echo "$(date -Is) $name metrics failed" >> "$LOG"
    uv run --no-sync mineral-id experiments record > /dev/null \
        || echo "$(date -Is) $name record failed" >> "$LOG"
    echo "$(date -Is) $name ok" >> "$LOG"
done < "$QUEUE"
echo "$(date -Is) queue done" >> "$LOG"
