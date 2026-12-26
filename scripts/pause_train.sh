#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${1:-runs/smollm2_300m}"
PAUSE_FILE="$RUN_DIR/PAUSE"

echo "Requesting clean pause for $RUN_DIR (creates $PAUSE_FILE)..."
touch "$PAUSE_FILE"

# Wait up to 90s for active smollm2.train process to finish current step & save latest.pt
for i in $(seq 1 90); do
    if ! pgrep -f "smollm2\.train.*--run $RUN_DIR" >/dev/null 2>&1; then
        echo "Training paused cleanly! Full state (weights + dense/sparse optimizers + RNG + cursor) is saved in $RUN_DIR/latest.pt."
        rm -f "$PAUSE_FILE"
        exit 0
    fi
    if [ "$i" -eq 1 ]; then
        echo "Waiting for current optimizer step (~19s) + atomic checkpoint save to finish..."
    fi
    sleep 1
done

echo "WARNING: Trainer still running after 90s; check $RUN_DIR/train.log."
exit 1
