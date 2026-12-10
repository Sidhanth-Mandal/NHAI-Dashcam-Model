#!/usr/bin/env bash
# Train Model A or B unattended: a new run folder, automatic restart after a crash (the restart resumes the same run
# from its last finished epoch), then the per-class threshold report. Run it inside tmux so it survives logging out.
#
#   bash run_overnight.sh a                  Model A with its defaults
#   bash run_overnight.sh b                  Model B
#   bash run_overnight.sh a --size m --hours 10     extra flags go to `train` (they only matter for the new run)
#
# Needs the venv active and NHAI_A_DATA / NHAI_B_DATA (or --data) and NHAI_RUNS set, as in README.md.
set -uo pipefail
cd "$(dirname "$0")"

MODEL=${1:-}
if [ "$MODEL" != a ] && [ "$MODEL" != b ]; then
    echo "usage: bash run_overnight.sh a|b [extra train flags]" >&2
    exit 2
fi
shift
SCRIPT=training/train_model_$MODEL.py
RUN=$(date +%Y%m%d-%H%M%S)_overnight
mkdir -p logs
LOG=logs/model_${MODEL}_${RUN}.log
TRIES=${TRIES:-5}
echo "model $MODEL, run $RUN, log $LOG" | tee -a "$LOG"

ok=0
for try in $(seq 1 "$TRIES"); do
    python "$SCRIPT" train --run "$RUN" "$@" 2>&1 | tee -a "$LOG"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then ok=1; break; fi
    echo "=== training stopped with an error (try $try of $TRIES); restarting in 60 s ===" | tee -a "$LOG"
    sleep 60
done
if [ "$ok" -ne 1 ]; then
    echo "=== giving up after $TRIES tries; see $LOG ===" | tee -a "$LOG"
    exit 1
fi
python "$SCRIPT" thresholds --run "$RUN" 2>&1 | tee -a "$LOG"
echo "=== done: report in the run folder (final_report.txt), log $LOG ===" | tee -a "$LOG"
