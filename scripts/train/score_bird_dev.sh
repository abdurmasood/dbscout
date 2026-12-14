#!/usr/bin/env bash
# Scores a training export on all of BIRD dev with the baseline's harness: serves it
# with vLLM on every GPU and runs `dbscout eval --engine vllm` (5 turns, temperature
# 0.6, top-p 0.95, top-k off, 3,000 tokens per turn). Resumable: rerun to continue.
#
#   scripts/train/score_bird_dev.sh [EXPORT] [RUN_NAME]
#
# EXPORT defaults to the final export of qwen3_4b_small.sh; the eval run folder is
# $REPO_ROOT/runs/RUN_NAME.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/train/env.sh
source "$REPO_ROOT/scripts/train/env.sh"

EXPORT="$(cd "${1:-$RUN_DIR/exports/global_step_30/policy}" && pwd)"
EVAL_RUN="$REPO_ROOT/runs/${2:-qwen3-4b-small-bird-dev}"
PORT=8000
CONCURRENCY=64  # 8 per GPU; SkyRL's SQL time limits are wall-clock, so stay moderate
gpus=$(nvidia-smi -L | wc -l)

cd "$REPO_ROOT"
# The vllm extra holds vLLM 0.35, the baseline's version; SkyRL's own vLLM is separate.
uv sync --locked --extra vllm

# No --reasoning-parser: SkyRL's grader needs the <think> text in the completion. The
# served name is the folder path, which `dbscout eval --model` checks against.
uv run --no-sync vllm serve "$EXPORT" --data-parallel-size "$gpus" --port "$PORT" \
    > "$WORK/vllm_serve.log" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/v1/models" > /dev/null; do
    kill -0 "$server" 2> /dev/null || { tail -50 "$WORK/vllm_serve.log" >&2; exit 1; }
    sleep 10
done

uv run --no-sync dbscout eval --engine vllm --model "$EXPORT" \
    --data-root "$DBSCOUT_DATA/db_files/data" --run-dir "$EVAL_RUN" \
    --max-turns 5 --concurrency "$CONCURRENCY" --server-url "http://127.0.0.1:$PORT"
cp "$WORK/vllm_serve.log" "$EVAL_RUN/"
