#!/usr/bin/env bash
# Start (or resume) `mineral-id review verify-boxes` in a detached tmux session.
#
#   scripts/run_verify_boxes.sh         # start / resume, then detach
#   tmux attach -t verify-boxes         # watch the progress bar (Ctrl-b d to detach)
#
# VLM_* settings come from .env (see .env.example). Every row checked by a previous
# run is skipped (--resume), so it is safe to run this again after a crash,
# a reboot or Ctrl-C.
set -euo pipefail

SESSION="${SESSION:-verify-boxes}"
cd "$(dirname "$0")/.."

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' is already running: tmux attach -t $SESSION"
    exit 1
fi

# Keep Hugging Face files inside the project (git-ignored), not in a shared ~/.cache.
HF_HOME="${HF_HOME:-$PWD/data/hf-home}"

tmux new-session -d -s "$SESSION" -x 160 -y 40 -c "$PWD" \
    "HF_HOME='$HF_HOME' uv run mineral-id review verify-boxes --resume --workers 2 $*; \
     echo; echo 'verify-boxes finished. Press Enter to close.'; read -r _"
echo "started in tmux session '$SESSION': tmux attach -t $SESSION"
