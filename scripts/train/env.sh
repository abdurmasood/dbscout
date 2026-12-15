# shellcheck shell=bash
# Paths and pins shared by the training scripts on the pod. Source it; don't run it.
# Everything lives on the container disk under WORK; override any of these first.

export WORK="${WORK:-/root/work}"
export DBSCOUT_DATA="${DBSCOUT_DATA:-$WORK/data/sql}"
export HF_HOME="${HF_HOME:-$WORK/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORK/uv-cache}"
export SKYRL_DIR="${SKYRL_DIR:-$WORK/SkyRL}"
export SKYRL_VENV="${SKYRL_VENV:-$WORK/venvs/skyrl}"
export RUN_DIR="${RUN_DIR:-$WORK/runs/qwen3-4b-small}"
export TIMER_DEADLINE_FILE="${TIMER_DEADLINE_FILE:-/root/self_delete.deadline}"
# What to train on: "skyrl" (SkyRL-SQL-653 after filtering, launches 1-4) or "bird"
# (BIRD train after filtering, built on the Mac by build_bird_train.py and copied to
# BIRD_TRAIN_FILE before pod_setup.sh runs).
export TRAIN_SET="${TRAIN_SET:-skyrl}"
export BIRD_TRAIN_FILE="${BIRD_TRAIN_FILE:-$DBSCOUT_DATA/bird_train/train_filtered.parquet}"
# The in-training eval set: Spider dev (launches 1-6), or BIRD train questions held
# back from training (run 7: heldout200.parquet from split_repeat.py; run 8: whole
# databases, heldout_dbs.parquet from split_heldout_dbs.py; copied from the Mac like
# BIRD_TRAIN_FILE).
export VAL_FILE="${VAL_FILE:-$DBSCOUT_DATA/validation.parquet}"
# Which reward environment scores the samples: "skyrl" (skyrl-gym's text2sql,
# launches 1-5) or "dbscout" (dbscout.gym, docs/gym-v1.md).
export GYM="${GYM:-skyrl}"

# SkyRL v0.3.0 is the only release that pins skyrl-gym==0.4.0, which dbscout pins.
export SKYRL_REPO="https://github.com/skyrl-project/SkyRL.git"
export SKYRL_TAG="skyrl-v0.3.0"
export SKYRL_COMMIT="f5bc3b78dfddfb352870d5d7430cd226e5785838"
export SKYRL_PYTHON="3.12"  # SkyRL's docker image and install docs use Python 3.12
export UV_VERSION="0.12.5"

# Must match dbscout.setup.pins.QWEN3_4B.
export QWEN3_REVISION="1cfa9a7208912126459214e8b04321603b3df60c"
export QWEN3_SNAPSHOT="$HF_HOME/hub/models--Qwen--Qwen3-4B/snapshots/$QWEN3_REVISION"

export PATH="$HOME/.local/bin:$PATH"
