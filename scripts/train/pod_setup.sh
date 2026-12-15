#!/usr/bin/env bash
# Prepares a RunPod 8xH100 pod for scripts/train/qwen3_4b_small.sh. Safe to rerun:
# every step skips what is already done.
#
# Run from the dbscout checkout on the pod, after starting the self-delete timer:
#   nohup setsid scripts/train/self_delete.sh 7 > /root/self_delete.log 2>&1 < /dev/null &
#   scripts/train/pod_setup.sh 2>&1 | tee /root/pod_setup.log
# With TRAIN_SET=bird (env.sh), first copy ~/data/bird_train/train_filtered.parquet
# from the Mac to $BIRD_TRAIN_FILE; this script then also unzips BIRD train's
# databases (32.4 GB) from data.zip and checks them.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/train/env.sh
source "$REPO_ROOT/scripts/train/env.sh"

step() { echo; echo "== $(date -u +%FT%TZ) $*"; }

step "Preflight"
if [[ "${ALLOW_NO_TIMER:-0}" != 1 ]] && ! pgrep -f self_delete.sh > /dev/null; then
    echo "The self-delete timer is not running; start it first (see the top of this file)." >&2
    exit 1
fi
gpus=$(nvidia-smi -L | wc -l)
driver_cuda=$(nvidia-smi | sed -n 's/.*CUDA Version: \([0-9.]*\).*/\1/p')
echo "GPUs: $gpus; driver supports CUDA $driver_cuda"
[[ "$gpus" == 8 ]] || { echo "Expected 8 GPUs (2 vLLM engines x TP4), got $gpus" >&2; exit 1; }
python3 -c "import sys; sys.exit(tuple(map(int, '$driver_cuda'.split('.'))) < (12, 8))" \
    || { echo "SkyRL v0.3.0 needs a driver for CUDA 12.8 or newer" >&2; exit 1; }
case "$TRAIN_SET" in
    skyrl) ;;
    bird) [[ -f "$BIRD_TRAIN_FILE" ]] \
        || { echo "TRAIN_SET=bird: copy train_filtered.parquet to $BIRD_TRAIN_FILE first" >&2; exit 1; } ;;
    *) echo "TRAIN_SET must be skyrl or bird, not $TRAIN_SET" >&2; exit 1 ;;
esac
[[ -f "$VAL_FILE" || "$VAL_FILE" == "$DBSCOUT_DATA/validation.parquet" ]] \
    || { echo "copy the eval set to $VAL_FILE first" >&2; exit 1; }
mkdir -p "$WORK" "$RUN_DIR"

step "System packages"
# SkyRL's FSDP workers fail with "undefined symbol: numa_parse_nodestring" without it.
if ! dpkg -s libnuma-dev > /dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq --no-install-recommends libnuma-dev
fi

step "uv $UV_VERSION"
if [[ "$(uv --version 2>/dev/null | cut -d' ' -f2)" != "$UV_VERSION" ]]; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_NO_MODIFY_PATH=1 sh
fi
uv --version

step "dbscout: dependencies, data, training databases, BIRD dev, model"
cd "$REPO_ROOT"
uv sync --locked
uv run python -m dbscout.setup disk
uv run python -m dbscout.setup data
uv run python -m dbscout.setup train-dbs
if [[ "$TRAIN_SET" == bird ]]; then
    uv run python -m dbscout.setup bird-train-dbs
fi
uv run python -m dbscout.setup bird-dev
uv run python -m dbscout.setup model
[[ -f "$QWEN3_SNAPSHOT/config.json" ]] || { echo "No model at $QWEN3_SNAPSHOT" >&2; exit 1; }

step "SkyRL $SKYRL_TAG"
if [[ ! -d "$SKYRL_DIR/.git" ]]; then
    git clone --quiet --depth 1 --branch "$SKYRL_TAG" "$SKYRL_REPO" "$SKYRL_DIR"
fi
actual=$(git -C "$SKYRL_DIR" rev-parse HEAD)
[[ "$actual" == "$SKYRL_COMMIT" ]] \
    || { echo "SkyRL is at $actual, expected $SKYRL_COMMIT" >&2; exit 1; }
# A base venv outside the checkout, as SkyRL's install docs advise (Ray ships the
# working directory to workers). This also fills the uv cache that the launch
# script's `uv run --isolated` installs from.
(cd "$SKYRL_DIR" && UV_PROJECT_ENVIRONMENT="$SKYRL_VENV" \
    uv sync --frozen --extra fsdp --python "$SKYRL_PYTHON")

step "Training set without empty-answer and date-dependent questions (SkyRL #2451)"
"$SKYRL_VENV/bin/python" "$REPO_ROOT/scripts/train/filter_train_data.py" \
    "$DBSCOUT_DATA/train.parquet" "$DBSCOUT_DATA/train_filtered.parquet"

step "Checks: packages, GPUs, every training and validation database"
"$SKYRL_VENV/bin/python" - "$DBSCOUT_DATA" <<'EOF'
import importlib.metadata as md
import os
import sys

import pandas as pd
import torch

versions = {p: md.version(p) for p in ("skyrl-gym", "vllm", "torch", "ray", "transformers")}
print(versions)
assert versions["skyrl-gym"] == "0.4.0", "SkyRL must use the skyrl-gym dbscout pins"
assert torch.cuda.device_count() == 8, f"torch sees {torch.cuda.device_count()} GPUs"

# Mirrors how skyrl_gym/envs/sql/env.py finds each row's database.
subdirs = {
    "synsql": "SynSQL-2.5M/databases",
    "spider": "spider/database",
    "bird": "bird/train/train_databases",
}
db_root = os.path.join(sys.argv[1], "db_files", "data")
for split in ("train", "train_filtered", "validation"):
    rows = pd.read_parquet(os.path.join(sys.argv[1], f"{split}.parquet"))
    missing = {
        (data, db_id)
        for data, db_id in zip(rows["data"], rows["db_id"])
        if not os.path.exists(os.path.join(db_root, subdirs[data], db_id, f"{db_id}.sqlite"))
    }
    print(f"{split}: {len(rows)} rows, {len(missing)} missing databases")
    assert not missing, sorted(missing)[:5]
EOF

if [[ "$TRAIN_SET" == bird ]]; then
    step "BIRD train: rows, databases, a sample of correct SQL, the SQL time limit"
    "$SKYRL_VENV/bin/python" "$REPO_ROOT/scripts/train/check_bird_train.py" \
        "$BIRD_TRAIN_FILE" "$DBSCOUT_DATA/db_files/data"
fi
if [[ "$VAL_FILE" != "$DBSCOUT_DATA/validation.parquet" ]]; then
    step "Held-back eval set (BIRD train questions): rows, databases, correct SQL"
    "$SKYRL_VENV/bin/python" "$REPO_ROOT/scripts/train/check_bird_train.py" \
        "$VAL_FILE" "$DBSCOUT_DATA/db_files/data"
fi

step "Ready. Free disk:"
df -h "$WORK" | tail -1
