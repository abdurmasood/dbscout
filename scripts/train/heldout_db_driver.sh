#!/usr/bin/env bash
# Run 8's stop logic on the pod (held-out databases; runs/heldout-db-plan-20261215/plan.md).
# Start it beside qwen3_4b_small.sh, with the same environment (MAX_STEPS etc.):
#   nohup setsid scripts/train/heldout_db_driver.sh > /root/driver.out 2>&1 < /dev/null &
#
# After the held-out-database evals of steps 20 and 30, repeat_report.py --rule
# heldout-db compares each with step 0's. If either is not "continue", stop training
# and score nothing. Otherwise train to MAX_STEPS, then score BIRD dev once: the final
# export if its dH is still up, else the step-30 export (KEEP_EXPORTS=30).
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/train/env.sh
source "$REPO_ROOT/scripts/train/env.sh"
TRAIN_OUT="${TRAIN_OUT:-/root/train.out}"   # qwen3_4b_small.sh's stdout
DRIVER_LOG="${DRIVER_LOG:-/root/run8.log}"
REPORT_DIR="${REPORT_DIR:-/root/report}"
SCORE_PREFIX="${SCORE_PREFIX:-qwen3-4b-heldout-db-run8}"
LAST_STEP="${MAX_STEPS:?set MAX_STEPS as for qwen3_4b_small.sh}"
ENTRYPOINT=dbscout.gym.skyrl_entrypoint
cd "$REPO_ROOT" || exit 1

note() { echo "$(date -u +%FT%TZ) $*" >> "$DRIVER_LOG"; }
# SkyRL evals before training, then every 10 steps: step N's eval is eval 1 + N/10.
wait_eval() {
    local need=$((1 + $1 / 10))
    until [[ "$(grep -c "Finished: 'eval'" "$TRAIN_OUT" 2> /dev/null)" -ge "$need" ]]; do
        pgrep -f "$ENTRYPOINT" > /dev/null || { note "training gone before step $1's eval"; return 1; }
        sleep 10
    done
}
report() {
    PYTHONPATH=src "$SKYRL_VENV/bin/python" scripts/train/repeat_report.py \
        "$RUN_DIR/exports" "$REPORT_DIR" --rule heldout-db >> "$DRIVER_LOG" 2>&1
}
is_up() { grep -q "^check at step $1: .* -> continue$" "$REPORT_DIR/stop_check.txt" 2> /dev/null; }
stop_training() {
    note "stopping training after step $1's eval"
    pkill -f "$ENTRYPOINT" || true
    sleep 15
    "$SKYRL_VENV/bin/ray" stop --force > /dev/null 2>&1 || true
    until [[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)" -lt 1000 ]]; do
        sleep 5
    done
    note "GPUs free"
}
score() {
    [[ -d "$RUN_DIR/exports/global_step_$1/policy" ]] || { note "no export $1"; return 1; }
    scripts/train/score_bird_dev.sh "$RUN_DIR/exports/global_step_$1/policy" \
        "$SCORE_PREFIX-step$1-bird-dev" > "/root/score_$1.log" 2>&1
    note "scored step $1 on BIRD dev, exit $?"
}

for step in 20 30; do
    wait_eval "$step" || exit 1
    report
    note "$(grep "^check at step $step:" "$REPORT_DIR/stop_check.txt" 2> /dev/null)"
    if ! is_up "$step"; then
        stop_training "$step"
        note "held-out databases not up at step $step: stop, BIRD dev not scored"
        exit 0
    fi
done
note "up at steps 20 and 30: training on to step $LAST_STEP"
wait_eval "$LAST_STEP" || note "no eval at step $LAST_STEP"
report
stop_training "$LAST_STEP"
if is_up "$LAST_STEP"; then
    score "$LAST_STEP"
else
    note "step $LAST_STEP not up: scoring the step-30 export instead"
    score 30
fi
note "driver done"
