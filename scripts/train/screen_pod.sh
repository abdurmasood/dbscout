#!/usr/bin/env bash
# Screens shards of training questions with the base model on one RTX 4090 pod: the
# GPU check's settings (docs/gym-v1.md), shard after shard from a queue.
#
# Run from the dbscout checkout on the pod, after starting the self-delete timer
# and copying the shards (shard_questions.py) to /root/shards/:
#   nohup setsid scripts/train/self_delete.sh 4 > /root/self_delete.log 2>&1 < /dev/null &
#   echo 3 > /root/queue.txt   # shard numbers, one per line; editable while it runs
#   nohup setsid scripts/train/screen_pod.sh > /root/screen.log 2>&1 < /dev/null &
#
# Setup as for the GPU check: dependencies with vLLM, OmniSQL's data.zip, BIRD
# train's databases, the pinned Qwen3-4B. Then it serves the model and runs
#   dbscout eval --engine vllm --questions /root/shards/shard-<k>.parquet \
#       --samples 5 --max-turns 6 --concurrency 32 --run-dir /root/runs/shard-<k>
# for each queued shard not yet in /root/done.txt, rereading the queue before each
# shard. A run folder already holding part of a shard (copied from another pod) is
# resumed. Sampling is dbscout eval's default: T 0.6, top-p 0.95, top-k off, 3,000
# tokens per turn, conversation layout.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
QUEUE=/root/queue.txt
DONE=/root/done.txt
SHARDS=/root/shards
RUNS=/root/runs
UV_VERSION="0.12.5"
export PATH="$HOME/.local/bin:$PATH"

step() { echo; echo "== $(date -u +%FT%TZ) $*"; }

pgrep -f self_delete.sh > /dev/null \
    || { echo "The self-delete timer is not running; start it first." >&2; exit 1; }
touch "$DONE"
cd "$REPO_ROOT"

step uv
if [[ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]]; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh
fi
step deps; uv sync --locked --extra vllm
step disk; uv run --no-sync python -m dbscout.setup disk
step data; uv run --no-sync python -m dbscout.setup data
step bird-train-dbs; uv run --no-sync python -m dbscout.setup bird-train-dbs
step model; uv run --no-sync python -m dbscout.setup model
df -h / | tail -1

step serve
snapshot=$(uv run --no-sync python -c \
    'from dbscout.cli import model_snapshot; print(model_snapshot("Qwen/Qwen3-4B"))')
# No --reasoning-parser: SkyRL's grader needs the <think> text in the completion.
uv run --no-sync vllm serve "$snapshot" --served-model-name Qwen/Qwen3-4B --port 8000 \
    > /root/vllm.log 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null || true' EXIT
until curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do
    kill -0 "$server" 2> /dev/null || { tail -50 /root/vllm.log >&2; exit 1; }
    sleep 5
done

next_shard() {
    grep -vxF -f "$DONE" "$QUEUE" 2> /dev/null | grep -m1 -x '[0-9][0-9]*' || true
}
while shard=$(next_shard) && [[ -n "$shard" ]]; do
    step "shard $shard"
    uv run --no-sync --with pyarrow dbscout eval --engine vllm \
        --questions "$SHARDS/shard-$shard.parquet" --samples 5 --max-turns 6 \
        --concurrency 32 --run-dir "$RUNS/shard-$shard" > "/root/eval-$shard.log" 2>&1
    tail -2 "/root/eval-$shard.log"
    echo "$shard" >> "$DONE"
done
step "queue empty"
