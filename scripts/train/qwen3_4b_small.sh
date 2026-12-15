#!/usr/bin/env bash
# Small GRPO run of Qwen3-4B on SkyRL-SQL-653 or BIRD train, on one 8xH100 pod.
#
# A copy of SkyRL's examples/train/text_to_sql/run_skyrl_sql.sh at skyrl-v0.3.0
# (commit f5bc3b7). Every line that differs from it is marked "recipe:" with the
# original value; docs/qwen3-small-run.md says why. Run scripts/train/pod_setup.sh
# first. Extra Hydra-style overrides can be appended as arguments.
#
#   scripts/train/qwen3_4b_small.sh                  # SkyRL-SQL-653 (launches 1-4)
#   TRAIN_SET=bird scripts/train/qwen3_4b_small.sh   # BIRD train (launch 5)
#   GYM=dbscout TRAIN_SET=bird scripts/train/qwen3_4b_small.sh   # dbscout's gym
#   GYM=dbscout TRAIN_SET=bird MAX_STEPS=80 EVAL_INTERVAL=10 KEEP_EXPORTS=30 \
#       BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_learnable.parquet \
#       scripts/train/qwen3_4b_small.sh                          # run 6
#   GYM=dbscout TRAIN_SET=bird MAX_STEPS=80 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
#       BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_repeat650.parquet \
#       VAL_FILE=$DBSCOUT_DATA/bird_train/heldout200.parquet \
#       scripts/train/qwen3_4b_small.sh                          # run 7
#   GYM=dbscout TRAIN_SET=bird MAX_STEPS=70 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
#       BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_minus_heldout_dbs.parquet \
#       VAL_FILE=$DBSCOUT_DATA/bird_train/heldout_dbs.parquet \
#       scripts/train/qwen3_4b_small.sh                          # run 8 (held-out databases)
#   GYM=dbscout TRAIN_SET=bird MAX_STEPS=70 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
#       BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_bird_spider.parquet \
#       VAL_FILE=$DBSCOUT_DATA/bird_train/heldout_dbs.parquet \
#       scripts/train/qwen3_4b_small.sh trainer.seed=9           # run 9 (8b with a new seed)
#
# trainer.seed (SkyRL's default 42, used by runs 1-8b) seeds the train data order, the
# vLLM engines' sampling and torch/numpy/random on the trainers.
# By default both stop after exactly 30 steps (MAX_STEPS) with a Spider-dev eval
# every 5 (EVAL_INTERVAL). Only the training file, the epoch count and the save
# intervals differ between the two (the TRAIN_SET block below). GYM picks the
# reward environment (the GYM block below; docs/gym-v1.md); its optional waste
# penalty is an extra argument, e.g. dbscout.waste_penalty=0.05. KEEP_EXPORTS lists
# export steps the pruning below never deletes, e.g. "30" to score it later.
# VAL_FILE (env.sh) is the eval set; EVAL_SAMPLES samples per eval question (default 1).
# Evals sample like the question screen and the BIRD dev scoring: temperature 0.6,
# top-p 0.95 (launches 1-6 left SkyRL's eval default, temperature 1.0, top-p 1.0).
#
# Writes to $RUN_DIR: train-<time>.log (the full log), rewards.tsv (average reward
# per step, refreshed every 2 minutes), tensorboard/ (every metric), ckpts/ (at
# most 1 resumable checkpoint), exports/ (Hugging Face weights) and manifest.txt.
# If the work disk passes 90%, the refresher stops training, saves the logs to
# $RUN_DIR/disk_guard/ and brings the self-delete deadline forward to 10 minutes away.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/train/env.sh
source "$REPO_ROOT/scripts/train/env.sh"

DATA_DIR="$DBSCOUT_DATA"
DB_PATH="$DBSCOUT_DATA/db_files/data"
CKPT_PATH="$RUN_DIR/ckpts"              # recipe: $HOME/ckpts/skyrl_sql_7B_ckpt
EXPORT_PATH="$RUN_DIR/exports"          # recipe: SkyRL's default, ~/exports/
MODEL_PATH="$QWEN3_SNAPSHOT"            # recipe: Qwen/Qwen2.5-Coder-7B-Instruct

NUM_GPUS=8
NUM_INFERENCE_ENGINES=2
TP_SIZE=4
MAX_INPUT_LENGTH=29000
MAX_GENERATE_LENGTH=3000
TRAIN_BATCH_SIZE=64                     # recipe: 256
MAX_STEPS="${MAX_STEPS:-30}"            # recipe: unset (epochs decide)
EVAL_INTERVAL="${EVAL_INTERVAL:-5}"     # recipe: 5
KEEP_EXPORTS="${KEEP_EXPORTS:-}"
EVAL_SAMPLES="${EVAL_SAMPLES:-1}"       # recipe: unset (1)
for number in "$MAX_STEPS" "$EVAL_INTERVAL" "$EVAL_SAMPLES" $KEEP_EXPORTS; do
    [[ "$number" =~ ^[1-9][0-9]*$ ]] || { echo "Not a step count: $number" >&2; exit 1; }
done
case "$TRAIN_SET" in
    skyrl)
        # The 359 of 653 questions left after dropping those whose correct SQL
        # returns no rows or reads the date (SkyRL issue #2451; pod_setup.sh writes it).
        TRAIN_FILE="$DATA_DIR/train_filtered.parquet"  # recipe: train.parquet
        TRAIN_DATABASES="$DB_PATH/SynSQL-2.5M/databases"
        # 359 // 64 = 5 steps per epoch (the train loader drops the last partial
        # batch), so 6 epochs = 30 steps.
        EPOCHS=6                        # recipe: 30 (653 // 256 = 2 steps x 30 = 60 steps)
        # SkyRL also saves at every epoch end, here every 5 steps.
        CKPT_INTERVAL=60
        HF_SAVE_INTERVAL=30
        ;;
    bird)
        # The 8,774 of 9,428 BIRD train questions kept by build_bird_train.py.
        # SkyRL then drops prompts over max_prompt_length (6,000 tokens): 456 of
        # them, measured with Qwen3-4B's chat template, leaving 8,318. Or a subset
        # of those (train_learnable.parquet, from select_learnable.py).
        TRAIN_FILE="$BIRD_TRAIN_FILE"
        TRAIN_DATABASES="$DB_PATH/bird/train/train_databases"
        # Enough epochs for MAX_STEPS: the train loader drops each epoch's last
        # partial batch. 8,318 // 64 = 129 steps per epoch, so 1 epoch for 30 steps.
        rows=$("$SKYRL_VENV/bin/python" -c \
            'import sys, pyarrow.parquet as pq; print(pq.read_metadata(sys.argv[1]).num_rows)' \
            "$TRAIN_FILE")
        steps_per_epoch=$(( rows / TRAIN_BATCH_SIZE ))
        (( steps_per_epoch > 0 )) || { echo "$TRAIN_FILE has under one batch" >&2; exit 1; }
        EPOCHS=$(( (MAX_STEPS + steps_per_epoch - 1) / steps_per_epoch ))
        # Save every 10 steps (exports at 10, 20, 30, ...), and at every epoch end.
        CKPT_INTERVAL=10
        HF_SAVE_INTERVAL=10
        ;;
    *) echo "TRAIN_SET must be skyrl or bird, not $TRAIN_SET" >&2; exit 1 ;;
esac
case "$GYM" in
    skyrl)
        ENTRYPOINT=skyrl.train.entrypoints.main_base
        ENV_CLASS=text2sql
        ;;
    dbscout)
        # Registers dbscout.gym's env, then runs SkyRL's trainer. SkyRL exports
        # PYTHONPATH to its Ray workers only with SKYRL_PYTHONPATH_EXPORT=1.
        ENTRYPOINT=dbscout.gym.skyrl_entrypoint
        ENV_CLASS=dbscout_sql
        export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
        export SKYRL_PYTHONPATH_EXPORT=1
        ;;
    *) echo "GYM must be skyrl or dbscout, not $GYM" >&2; exit 1 ;;
esac
# wandb needs an account key on the pod; tensorboard writes local files instead.
LOGGER="${LOGGER:-tensorboard}"         # recipe: wandb

for path in "$MODEL_PATH/config.json" "$TRAIN_FILE" "$VAL_FILE" "$TRAIN_DATABASES" "$DB_PATH/spider/database"; do
    [[ -e "$path" ]] || { echo "Missing $path; run scripts/train/pod_setup.sh first" >&2; exit 1; }
done

mkdir -p "$RUN_DIR"
LOG="$RUN_DIR/train-$(date -u +%Y%m%dT%H%M%SZ).log"
export TENSORBOARD_DIR="$RUN_DIR/tensorboard"
# Every Ray worker runs the driver's interpreter, the venv pod_setup.sh built. Under
# `uv run`, Ray's uv hook makes each worker build its own copy of the environment
# (~16 GB); on RunPod's overlay disk uv cannot hardlink, so ~20 full copies filled
# 350 GB at startup on 2026-12-14. Ray enables that hook for any driver started by
# `uv run`, or when RAY_RUNTIME_ENV_HOOK is set; rule out both.
unset RAY_RUNTIME_ENV_HOOK
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
DISK_LIMIT_PERCENT=90
# generator.sampling_params.logprobs=null below: on 2026-12-14 vLLM 0.23 returned a NaN
# token logprob that it could not encode as JSON, and SkyRL stopped at step 8. With the
# "regular" PPO loss and no off-policy correction, SkyRL v0.3.0 reads rollout logprobs
# only for a logged metric (rollout vs. trainer logprob gap); the loss uses the trainer's
# own forward-pass logprobs.
# generator.use_conversation_multi_turn=true below: each SQL result goes in its own user
# message, and each model turn is closed with <|im_end|>, as in upstream's
# run_skyrl_sql_conversation_format.sh. With false, every turn shares one assistant
# message. Qwen3-4B writes <think> only at the start of an assistant message, so after a
# SQL result it skipped <think>, and SkyRL's format check scored every answer that ran
# a query -1 (third launch, 2026-12-14).

{
    echo "started: $(date -u +%FT%TZ)"
    echo "log: $LOG"
    echo "dbscout commit: $(git -C "$REPO_ROOT" rev-parse HEAD)$(git -C "$REPO_ROOT" diff --quiet || echo ' (dirty)')"
    echo "SkyRL commit: $(git -C "$SKYRL_DIR" rev-parse HEAD)"
    echo "model: $MODEL_PATH"
    echo "train set: $TRAIN_SET"
    echo "gym: $GYM ($ENTRYPOINT, env_class=$ENV_CLASS)"
    echo "steps: $MAX_STEPS, epochs: $EPOCHS, eval every $EVAL_INTERVAL x $EVAL_SAMPLES samples, keep exports: ${KEEP_EXPORTS:-none}"
    sha256sum "$TRAIN_FILE" "$VAL_FILE"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sort | uniq -c
    echo "extra overrides: $*"
} > "$RUN_DIR/manifest.txt"

refresh_rewards() {
    python3 "$REPO_ROOT/scripts/train/reward_log.py" "$LOG" > "$RUN_DIR/rewards.tsv.tmp" \
        && mv "$RUN_DIR/rewards.tsv.tmp" "$RUN_DIR/rewards.tsv"
}
# SkyRL exports every HF_SAVE_INTERVAL steps and at every epoch end (fp32, ~16 GB
# each) and never prunes exports. Keep the two newest, so a complete one survives while the next is written.
prune_exports() {
    find "$EXPORT_PATH" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' 2> /dev/null \
        | sort -V | sed '$d' | sed '$d' \
        | { if [[ -n "$KEEP_EXPORTS" ]]; then
                grep -v -E "/global_step_(${KEEP_EXPORTS// /|})$"
            else cat; fi; } \
        | xargs -r rm -rf
}
disk_percent() {
    df -P "$WORK" | awk 'NR == 2 { sub("%", "", $5); print $5 }'
}
# A full disk crashes training and can leave the pod billing; stop well before that.
# The pod is deleted 10 minutes later by self_delete.sh, leaving time to copy logs off.
disk_guard() {
    local used
    used=$(disk_percent)
    (( used <= DISK_LIMIT_PERCENT )) && return 0
    echo "$(date -u +%FT%TZ) disk ${used}% > ${DISK_LIMIT_PERCENT}%: stopping training" \
        | tee -a "$RUN_DIR/disk_guard.log" >> "$LOG"
    pkill -f "$ENTRYPOINT" || true
    "$SKYRL_VENV/bin/ray" stop --force > /dev/null 2>&1 || true
    mkdir -p "$RUN_DIR/disk_guard"
    cp -r /tmp/skyrl-logs /tmp/ray/session_latest/logs/raylet.err "$RUN_DIR/disk_guard/" 2> /dev/null || true
    du -xsh "$WORK"/* /tmp/ray > "$RUN_DIR/disk_guard/du.txt" 2>&1 || true
    echo $(( $(date +%s) + 600 )) > "$TIMER_DEADLINE_FILE"
}
# Detached from stdout so a sleeping refresher never holds the caller's pipe open.
(while sleep 120; do
    refresh_rewards || true
    prune_exports || true
    disk_guard || true
done) > /dev/null 2>&1 &
refresher=$!
trap 'kill "$refresher" 2> /dev/null || true; refresh_rewards || true' EXIT

cd "$SKYRL_DIR"
# The venv holds exactly SkyRL's uv.lock with the fsdp extra (pod_setup.sh: uv sync
# --frozen --extra fsdp). recipe: uv run --isolated --extra fsdp -m ...
"$SKYRL_VENV/bin/python" -m "$ENTRYPOINT" `# recipe: skyrl.train.entrypoints.main_base` \
  trainer.algorithm.advantage_estimator="grpo" \
  data.train_data="['$TRAIN_FILE']" \
  data.val_data="['$VAL_FILE']" `# recipe: validation.parquet` \
  trainer.policy.model.path="$MODEL_PATH" \
  trainer.epochs=$EPOCHS \
  trainer.max_training_steps="$MAX_STEPS" `# recipe: unset` \
  trainer.placement.colocate_all=true \
  trainer.strategy=fsdp \
  trainer.policy.fsdp_config.cpu_offload=false \
  trainer.ref.fsdp_config.cpu_offload=true \
  trainer.policy.optimizer_config.max_grad_norm=0.5 \
  trainer.policy.sequence_parallel_size=1 \
  trainer.placement.policy_num_gpus_per_node=$NUM_GPUS \
  trainer.placement.ref_num_gpus_per_node=$NUM_GPUS \
  generator.inference_engine.num_engines=$NUM_INFERENCE_ENGINES \
  generator.inference_engine.tensor_parallel_size=$TP_SIZE \
  trainer.train_batch_size=$TRAIN_BATCH_SIZE \
  trainer.micro_forward_batch_size_per_gpu=8 \
  trainer.micro_train_batch_size_per_gpu=1 \
  trainer.max_prompt_length=6000 \
  generator.max_input_length=$MAX_INPUT_LENGTH \
  generator.sampling_params.max_generate_length=$MAX_GENERATE_LENGTH \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy_mini_batch_size=$TRAIN_BATCH_SIZE `# recipe: 256` \
  trainer.algorithm.use_kl_loss=false \
  trainer.ckpt_interval=$CKPT_INTERVAL `# recipe: 60` \
  trainer.hf_save_interval=$HF_SAVE_INTERVAL `# recipe: 30` \
  trainer.max_ckpts_to_keep=1 `# recipe: unset (-1, keep all)` \
  trainer.export_path="$EXPORT_PATH" `# recipe: unset` \
  trainer.dump_data_batch=true \
  generator.inference_engine.backend=vllm \
  generator.inference_engine.run_engines_locally=true \
  generator.inference_engine.weight_sync_backend=nccl \
  generator.batched=false \
  environment.env_class=$ENV_CLASS `# recipe: text2sql` \
  generator.use_conversation_multi_turn=true `# recipe: false` \
  generator.append_eos_token_after_stop_str_in_multi_turn=true `# recipe: unset (default true)` \
  generator.n_samples_per_prompt=5 \
  generator.inference_engine.gpu_memory_utilization=0.7 \
  generator.max_turns=6 \
  generator.sampling_params.temperature=0.6 \
  generator.sampling_params.top_p=0.95 \
  generator.sampling_params.logprobs=null `# recipe: unset (1)` \
  generator.sampling_params.stop='["</sql>", "</solution>"]' \
  generator.eval_sampling_params.stop='["</sql>", "</solution>"]' \
  generator.eval_sampling_params.max_generate_length=$MAX_GENERATE_LENGTH \
  generator.eval_sampling_params.temperature=0.6 `# recipe: unset (1.0)` \
  generator.eval_sampling_params.top_p=0.95 `# recipe: unset (1.0)` \
  generator.eval_sampling_params.logprobs=null `# recipe: unset (1)` \
  generator.eval_n_samples_per_prompt="$EVAL_SAMPLES" `# recipe: unset (1)` \
  environment.skyrl_gym.text2sql.db_path="$DB_PATH" \
  trainer.logger="$LOGGER" \
  trainer.project_name="dbscout" `# recipe: skyrlsql` \
  trainer.run_name="qwen3_4b_small" `# recipe: skyrlsql_repro` \
  trainer.resume_mode=latest \
  trainer.ckpt_path="$CKPT_PATH" \
  trainer.eval_batch_size=1024 \
  trainer.eval_before_train=true \
  trainer.eval_interval="$EVAL_INTERVAL" \
  "$@" 2>&1 | tee "$LOG"
