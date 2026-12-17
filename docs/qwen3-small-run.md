# Small Qwen3-4B GRPO run (P2, first try)

_Prepared 2026-12-14. Not launched: launching needs the owner's go, because it rents an 8×H100 pod._

The first Qwen3-4B training run: SkyRL's text-to-SQL recipe, with the batch cut from 256 to 64 so it finishes in about 30 steps instead of 60. Its job is to show that the pipeline works on Qwen3-4B and whether BIRD dev accuracy moves.

```
pod_setup.sh ──► qwen3_4b_small.sh ──► dbscout eval (BIRD dev) ──► copy back ──► delete pod
 data, model,     30 GRPO steps,          1,534 questions,           rewards.tsv,
 SkyRL v0.3.0     ~3.5 h                  same harness as baseline   run folders
```

## Files

| File | What it does |
|---|---|
| `scripts/train/qwen3_4b_small.sh` | The launch script: SkyRL's `run_skyrl_sql.sh` with the changes below, each marked `recipe:` inline |
| `scripts/train/pod_setup.sh` | Rerunnable pod setup: libnuma, uv, dbscout's pinned data and model, the training databases, SkyRL at `skyrl-v0.3.0` (commit checked), then checks that every training and validation row finds its database |
| `scripts/train/self_delete.sh` | Detached timer that deletes the pod at a deadline with the pod-scoped `RUNPOD_API_KEY` RunPod injects; the deadline can be extended |
| `scripts/train/score_bird_dev.sh` | Serves an export with vLLM on all GPUs and runs `dbscout eval --engine vllm` on BIRD dev with the baseline's settings |
| `scripts/train/reward_log.py` | Turns the training log into `rewards.tsv`: average reward per step (the launch script refreshes it every 2 minutes) |
| `scripts/train/env.sh` | Paths and pins shared by the scripts |
| `src/dbscout/setup/train_dbs.py` | New setup step `python -m dbscout.setup train-dbs`: unzips only the SynSQL-2.5M and Spider database folders (1.8 GB) from `data.zip` and makes them read-only |
| `src/dbscout/data/train_filter.py` | Pure keep/drop rule for training questions (empty correct answer, or depends on today's date) and the checks on the committed dropped list |
| `src/dbscout/data/skyrl_sql_653_dropped.json` | The 294 dropped training rows: index, `db_id` and reason for each, pinned to `train.parquet`'s SHA-256 |
| `scripts/train/decide_dropped.py` | Run once, locally, to write that list: executes every correct SQL with skyrl-gym 0.4.0's own executor |
| `scripts/train/filter_train_data.py` | Builds `train_filtered.parquet` from `train.parquet` and the list (pyarrow; runs in SkyRL's venv from `pod_setup.sh`); fails if the file, a row or the count does not match |
| `TRAIN_SET=bird` (`env.sh`) | Trains on BIRD train instead (fifth launch). `pod_setup.sh` then also runs `python -m dbscout.setup bird-train-dbs` (unzips BIRD train's 69 databases, 32.4 GB, from `data.zip`) and `check_bird_train.py`; the launch script switches the training file, `epochs=1` and saves every 10 steps |
| `scripts/train/check_bird_train.py` | On the pod: the copied BIRD parquet's SHA-256 and 8,774 rows, every database in place, 64 sampled correct SQLs return rows, and the SQL tool cuts a slow query on the 129M-row table at 5 s |
| `scripts/train/zero_signal.py` | Per step, the share of GRPO groups whose 5 samples all scored the same (advantage 0), from the batch dumps (`dump_data_batch=true`); runs in SkyRL's venv |
| `scripts/train/split_repeat.py` | Run 7: splits `train_learnable.parquet` into two disjoint random sets with a fixed seed (`dbscout.gym.repeat_split`): 650 questions to train on repeatedly and 200 held back for the in-training eval; prints each file's SHA-256 and the base model's exact rate on it from the question screen |
| `VAL_FILE`, `EVAL_SAMPLES` (`env.sh`, launch script) | The in-training eval set (default Spider dev) and samples per eval question (default 1). Evals now sample at temperature 0.6, top-p 0.95 with `logprobs=null`; launches 1-6 used SkyRL's eval defaults (temperature 1.0, top-p 1.0, logprobs 1) |
| `scripts/train/repeat_report.py` | Run 7: per-step practice exact rate T and tied-group share, the held-back exact rate H at every eval, and the round-30 check (`dbscout.gym.repeat_rule`: dT and dH with standard errors) |

## Differences from `run_skyrl_sql.sh`

Upstream file: `examples/train/text_to_sql/run_skyrl_sql.sh` at tag `skyrl-v0.3.0` (commit `f5bc3b7`). Checked by a dry run: the launch script run locally with stand-ins for SkyRL's Python, `nvidia-smi` and the data files, which prints the composed command instead of training. Its overrides were diffed against both upstream text-to-SQL scripts. Against `run_skyrl_sql_conversation_format.sh` (the same recipe with the two turn-layout settings below) the only differences are the rows of this table; against `run_skyrl_sql.sh` there are also those two settings. Last done 2026-12-14, after the turn-layout fix.

| Setting | Recipe | Here | Why |
|---|---|---|---|
| `trainer.policy.model.path` | `Qwen/Qwen2.5-Coder-7B-Instruct` | local snapshot of `Qwen/Qwen3-4B@1cfa9a72` | The model under test, at dbscout's pinned commit (SkyRL has no revision setting, so pass the folder) |
| `trainer.train_batch_size` | 256 | 64 | Small run |
| `trainer.policy_mini_batch_size` | 256 | 64 | Kept equal to the batch: one optimizer step per training step, as in the recipe |
| `data.train_data` | `train.parquet` (653 questions) | `train_filtered.parquet` (359) | SkyRL #2451, option A below |
| `trainer.epochs` | 30 (2 steps/epoch → 60 steps) | 6 (5 steps/epoch → 30 steps) | 359 // 64 = 5; the train loader drops the last partial batch |
| `generator.use_conversation_multi_turn` | `false` | `true` | Each SQL result in its own user message, so every model turn starts a new assistant message and Qwen3-4B opens it with `<think>`. See "Turn layout" below |
| `generator.append_eos_token_after_stop_str_in_multi_turn` | unset (default `true`) | `true` | Set explicitly, as upstream's `run_skyrl_sql_conversation_format.sh` does: closes a turn that ended on `</sql>` or `</solution>` with `<\|im_end\|>`, as the chat template expects |
| `generator.sampling_params.logprobs` | unset (1) | `null` | vLLM 0.23 returned a NaN logprob it could not encode, which stopped the second launch. With the `regular` loss and no off-policy correction, SkyRL v0.3.0 reads rollout logprobs only for a logged metric (checked in `ppo_utils.py`: `REGULAR` is in `LOSSES_WITH_OLD_LOGPROBS`; `off_policy_correction_enabled` is false with the defaults) |
| `trainer.max_ckpts_to_keep` | unset (keep all) | 1 | Disk cap; resuming needs only the latest |
| `trainer.export_path` | unset (`~/exports/`) | `$RUN_DIR/exports` | Keep all outputs in one folder |
| `trainer.logger` | `wandb` | `tensorboard` (`LOGGER=wandb` to switch back) | wandb would need an account key on the pod |
| `trainer.project_name`, `run_name` | `skyrlsql`, `skyrlsql_repro` | `dbscout`, `qwen3_4b_small` | Labels only |
| Data, database and checkpoint paths | `$HOME/...` | under `$WORK` | Pod layout |
| How it starts | `uv run --isolated --extra fsdp -m ...` | `$SKYRL_VENV/bin/python -m ...`, with Ray's uv hook off | `pod_setup.sh` builds that venv once from SkyRL's `uv.lock` (`uv sync --frozen --extra fsdp`) and every Ray worker shares it. Under `uv run`, Ray has each worker build its own copy; see the first launch below |

Everything else is the recipe's: GRPO, 8 GPUs, 2 vLLM engines × TP 4 colocated, n = 5, 6 turns, prompt 6,000 / input 29,000 / 3,000 tokens per turn, lr 1e-6, no KL, temperature 0.6, top-p 0.95, eval on Spider dev before training and every 5 steps.

**Matches the baseline harness, unchanged:** Qwen3 thinking stays on (SkyRL passes no `chat_template_kwargs`, so the template's default `enable_thinking=true` applies, as in `dbscout eval`); top-k stays off (SkyRL sends `top_k=-1`; the baseline sends 0); same system prompt, tags and reward function (skyrl-gym 0.4.0 on both sides); same turn layout (`dbscout eval` defaults to `--turn-layout conversation`, which builds the prompt text the way SkyRL builds its token ids in this mode).

**One harness difference to know about:** the recipe trains with 6 turns, the baseline was scored with 5. The scoring plan below scores with 5 to compare against the baseline.

**Checkpoints are saved more often than the intervals suggest.** SkyRL saves a checkpoint and a Hugging Face export at every epoch end, whatever `ckpt_interval` says (`trainer.py`: `is_epoch_end or step % interval == 0`). Here that is every 5 steps: 6 checkpoints and 6 exports. The cap keeps 1 checkpoint (2 on disk while the next is written). SkyRL never prunes exports, so the launch script deletes all but the two newest every 2 minutes; the final one, `global_step_30`, is the one scored.

## Pod plan

| | |
|---|---|
| GPU | 8 × H100 SXM 80 GB (`NVIDIA H100 80GB HBM3`), secure cloud. The recipe's layout needs 8 GPUs on one node. |
| Price | **$4.39 per GPU-hour, $35.12/h for the pod** (read 2026-12-14 with `runpod.get_gpu`; same as 2026-12-13). Stock: MEDIUM overall, LOW in each listed data center. |
| Image | `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404` (RunPod's default PyTorch template: CUDA 12.8.1, SSH, `runpodctl`). The image's own torch is unused; SkyRL brings torch 2.11 in its venv. Create with `minCudaVersion` 12.8. |
| Container disk | **350 GB**, no volume (arithmetic below). If RunPod refuses that much container disk, use 100 GB container + 300 GB volume and set `WORK=/workspace/work`. |
| Self-delete timer | **7 hours** (expected 4.75 h + ~47%). Worst case $246. |

**Disk**

| Item | GB | Basis |
|---:|---:|---|
| `data.zip` | 22.2 | pinned size |
| Training databases (SynSQL 0.94 + Spider 0.88) | 1.8 | sizes in `data.zip`'s directory |
| BIRD dev, for scoring | 1.7 | pinned size |
| Qwen3-4B | 8.1 | pinned size |
| SkyRL: uv cache + one venv (torch, vLLM 0.23, flash-attn, flashinfer) | 41 | measured on the pod: 25 cache + 16 venv; uv cannot hardlink on RunPod's disk, so the venv is a full copy |
| dbscout + vLLM 0.35 for scoring | 18 | venv 8.9 measured, cache estimated |
| Checkpoints: 4.02 B params × 12 bytes (fp32 weights + 2 Adam moments) = 48 GB; 1 kept + 1 being written before cleanup | 96 | SkyRL deletes old ones after saving the new one |
| Hugging Face exports (fp32 full state dict, 16 GB each): 2 kept + 1 being written | 48 | written every 5 steps; the launch script prunes older ones |
| Batch dumps (`dump_data_batch=true`), eval dumps, Ray logs | 10 | estimate |
| **Total** | **247** | 70% of 350 GB. The launch script stops training and deletes the pod 10 minutes later if the disk passes 90% |

**Time and cost** (estimates; nothing here has run on a GPU yet)

| Phase | Minutes | Basis |
|---|---:|---|
| Boot, `pod_setup.sh` (SkyRL wheels, 32 GB of data and model, unzip) | 30 | |
| Ray, 2 vLLM engines, FSDP start-up | 5 | |
| 30 steps × ~6 min | 180 | per step: rollouts ~4 min (320 trajectories, up to 6 turns × 3,000 tokens; the slowest one sets the pace), training ~1.5 min (~1e17 FLOPs on 8 H100s at ~35% use), weight sync and offload ~0.5 min |
| 7 Spider-dev evals (1,034 questions each) × ~5 min | 35 | before training, then every 5 steps |
| 6 checkpoints + 6 exports | 10 | ~380 GB written |
| BIRD dev scoring on the pod (plan below) | 15 | baseline took 40 min on one RTX 4090; 8 H100s are far faster |
| Copy back, slack | 10 | |
| **Total** | **~285 (4.75 h)** | **≈ $167** at $35.12/h; plausible range 3.5–6 h, $123–$211 |

Check the time per step after step 3 (`timing/` in the log, or the gaps between `rewards.tsv` rows). Above ~10 min per step the run will outlast the timer: extend the deadline or stop. Setting `trainer.eval_interval=10` would save ~15 min ($9).

## Runbook

1. **Owner's go.** Create the pod with the settings above (`ports="22/tcp"`). Nothing in this repo creates pods.
2. Get this branch onto the pod without pushing: a `git bundle` or tarball copied over SSH.
3. Start the timer first: `nohup setsid scripts/train/self_delete.sh 7 > /root/self_delete.log 2>&1 < /dev/null &`. `pod_setup.sh` refuses to run without it.
4. `scripts/train/pod_setup.sh 2>&1 | tee /root/pod_setup.log` (also builds `train_filtered.parquet`)
5. `nohup scripts/train/qwen3_4b_small.sh > /root/train.out 2>&1 &`, then watch `$RUN_DIR/rewards.tsv`.
6. Score BIRD dev: `scripts/train/score_bird_dev.sh 2>&1 | tee /root/score.log` (below).
7. Copy back `rewards.tsv`, `manifest.txt`, `tensorboard/`, the last `train-*.log` and the eval run folder. Weights stay on the pod unless a way to move 8–16 GB is set up.
8. Delete the pod and confirm `runpod.get_pods()` is empty. The timer is only the backstop.

## Scoring the trained checkpoint on BIRD dev

Score the final export (`$RUN_DIR/exports/global_step_30/policy`, which includes the tokenizer) on the same pod, before deleting it: the GPUs are already paid for, and the weights need no transfer.

- **Harness:** `dbscout eval` exactly as in the baseline: SkyRL's text2sql env, skyrl-gym 0.4.0, 5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn, vLLM 0.35.0, `PYTHONHASHSEED=0`. Optionally a second pass with `--max-turns 6`, the training horizon (~10 more minutes).
- **Engine:** `scripts/train/score_bird_dev.sh`: `vllm serve <export> --data-parallel-size 8` (vLLM 0.35 from dbscout's `vllm` extra; the served name is the folder path), no reasoning parser (so `<think>` text stays in the completion), then `dbscout eval --engine vllm --model <export> --concurrency 64`. Concurrency stays moderate: SkyRL's SQL limits (5 s per call, 30 s grading) are wall-clock, and the baseline at 32 in flight saw 5 timeouts.
- **Main bar: SkyRL score and answer correct vs the conversation-layout baseline** (58.0% and 58.5%, format OK 97.8%; [results.md](results.md)). Report average tool calls, invalid-SQL rate and the per-difficulty table beside them. One standard error at 1,534 questions is about 1.3 points, so call a gain real only above about 61%. Best possible SkyRL score is 99.87%. The earlier single-message baseline (56.4% answer correct, 5.2% SkyRL score) is not comparable to a model trained in the conversation layout.
- **Local model folders:** `dbscout eval --model` takes a folder as well as a Hugging Face repo id. For a folder it checks that the server's model root is that same path (a cache snapshot is still matched by its commit) and records the SHA-256 of each weight file in the manifest as `model_sha256`, in place of `model_revision`.

## SkyRL issue #2451: empty correct answers

SkyRL's reward compares result sets (`frozenset(rows)`). When the correct SQL returns no rows, any query that returns no rows scores 1.0.

Reproduced locally with the pinned skyrl-gym 0.4.0 and the 591 training databases (taken from `data.zip` by range reads): a constant `SELECT 1 WHERE 0` scores 1.0 on **290 of 653** training questions (283 of 540 SynSQL, 7 of 113 Spider). **22** questions depend on today's date (21 use `'now'`, one `CURRENT_TIMESTAMP`); 18 of them are among the 290. The issue also reports 49 of 1,034 Spider-dev questions (the in-training eval set).

BIRD dev, the scoring set, is not affected: none of its 1,534 correct queries returns no rows (checked the same way). 16 use the current date (ages from birth dates), but the correct SQL and the model's SQL run at the same moment, so that does not bias the score.

**Options, all in dbscout's own code, none changing SkyRL:**

| | What | Size | In this first run? |
|---|---|---|---|
| **A. Filter the data (chosen)** | Drop the 290 empty-answer questions and all 22 date-dependent ones → 359 questions. A script runs each correct SQL with skyrl-gym's own executor and writes `train_filtered.parquet` plus the dropped indices; commit the index list so the set does not drift with the date. Run it in SkyRL's venv on the pod (it has pandas and pyarrow; dbscout doesn't, so no new dependency). 359 // 64 = 5 steps per epoch, so `trainer.epochs=6` keeps 30 steps. | ~60 lines + tests for the pure keep/drop function; ~2–3 h with review | **Yes, chosen 2026-12-14.** Two changed overrides (`data.train_data`, `trainer.epochs`); no change to SkyRL, the env or the reward. |
| B. Override the reward | A dbscout env class (subclass of skyrl-gym's `SQLEnv`) that gives 0 when the correct result is empty, registered in SkyRL through a small dbscout entrypoint that calls `skyrl_gym.envs.register` and then SkyRL's `main_base`; dbscout installed into SkyRL's run with `uv run --with`. | ~40 lines env + ~30 entrypoint + tests; ~1 day, plus a GPU smoke test of the Ray/uv plumbing | Not advised. It also scores right answers 0 on those questions, so all 5 samples tie and GRPO learns nothing from them: the same effect as A, but paying for 44% wasted rollouts. Its one upside: the same wrapper could carry dbscout's read-only SQLite guard into training. |
| C. Leave it, measure it | Train as the recipe does; afterwards count, from the batch dumps, how often final answers return no rows. | Analysis only | Default if A isn't ready. |

**Chosen: A** (owner's decision, 2026-12-14). Why: upstream's curves are for a 7B Coder model at batch 256, so keeping the recipe unchanged buys no comparison; and with 44% of prompts rewarding "return nothing", a drop or rise on BIRD dev couldn't be told apart from reward hacking, which is the question this run exists to answer.

**Result of the filter** (`decide_dropped.py`, run once on 2026-12-14 with skyrl-gym 0.4.0's `execute_sql_wrapper_single`, the code that scores rewards):

| | Questions |
|---|---:|
| Training set | 653 (540 SynSQL, 113 Spider) |
| Dropped: depends on today's date (checked first) | 22 |
| Dropped: correct SQL returns no rows (and not date-dependent) | 272 |
| **Kept** | **359** (253 SynSQL, 106 Spider) |

Each question's database is found by `db_id` under both roots and must exist in exactly the one its `data` column names (`data_source` says `synsql` for all 653 rows, so it can't tell them apart). The list is committed, with each row's index, `db_id` and reason and the SHA-256 of `train.parquet`, so the training set does not change with the date; `filter_train_data.py` refuses a different `train.parquet`, an out-of-range or repeated index, a `db_id` mismatch or a wrong row count.

**Why so many correct answers are empty:** SynSQL's databases are tiny. Across the 530 used here, tables hold a median of 2 rows (max 16), so most filtered queries match nothing; 86 of the 283 empty SynSQL answers come from databases with no rows at all.

## First launch (2026-12-14): crashed at startup

Pod `98snfx74y7pgos` ran 18 minutes (07:08–07:26 UTC, $10.41). `pod_setup.sh` passed every check in 4 minutes, then training failed before step 1 with `ActorUnschedulableError`: the disk filled while Ray started its workers. The launch then used `uv run --isolated`, so Ray's uv hook had each worker run `uv run --isolated` again and build its own ~16 GB environment, and uv logged "Failed to hardlink files; falling back to full copy". About 20 copies filled the 350 GB disk. The launch script now starts SkyRL with the venv's own Python and turns Ray's uv hook off (`RAY_ENABLE_UV_RUN_RUNTIME_ENV=0`, `RAY_RUNTIME_ENV_HOOK` unset; Ray 2.56 only applies the hook to a driver started by `uv run` or when that variable is set). SkyRL's `ray.init` passes only environment variables, so workers inherit the driver's interpreter.

## Second launch (2026-12-14): crashed at step 8

Pod `qxbrbwmxkii9c8` ran 25.5 minutes (07:32–07:58 UTC, $13.84). With the shared venv, workers started without building environments and the disk stayed at 19% until the first checkpoint (43% after it). Steps took about 85 s each, not the 6 minutes estimated.

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Average training reward | −0.750 | −0.684 | −0.472 | −0.278 | −0.150 | +0.209 | +0.469 |

Spider dev (1,034 questions, share scoring 1.0): **20.8%** before training (mean score −0.520), **67.4%** after step 5 (+0.553).

At step 8, vLLM 0.23's `/inference/v1/generate` could not encode one response as JSON ("Out of range float values are not JSON compliant: nan", most likely a NaN token logprob) and returned HTTP 400. SkyRL treats any 4xx as fatal and the run stopped. Training itself was stable (grad norm ~0.33, entropy ~0.1). The pod was terminated with the step-5 checkpoint on it; the logs, rewards, tensorboard and eval dumps were kept. Fix, used from the third launch: `generator.sampling_params.logprobs=null`. This recipe uses the rollout logprobs only for a logged metric (there is no off-policy correction), so the responses would then carry no logprob floats.

## Third launch (2026-12-14): finished 30 steps

Pod `pvrcyswil26ny3` ran 08:06–09:20 UTC (about 74 minutes, about $41–43): about 3 minutes of setup, 63 minutes of training and 7 minutes of BIRD dev scoring. With `logprobs=null` there was no NaN and all 30 steps finished. The disk peaked at about 52%. Results are in `runs/qwen3-4b-small-run3-20261214/` in the main checkout (gitignored); the model export was not kept.

Average training reward: −0.756 at step 1, +0.181 at step 6, then 0.27–0.53 to the end (+0.528 at step 30).

| Spider dev, after step | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Share scoring 1.0 | 18.2% | 66.7% | 73.5% | 72.3% | 74.8% | 74.5% | 74.6% |

BIRD dev, all 1,534 questions (`dbscout eval --engine vllm`, 5 turns), against the untrained baseline:

| | Answer correct | SkyRL correct | Format OK |
|---|---:|---:|---:|
| Overall | 56.6% (56.4%) | 56.1% (5.2%) | 95.6% (10.6%) |
| Simple (925) | 63.8% (65.1%) | 63.5% (5.1%) | 97.3% (7.9%) |
| Moderate (464) | 47.0% (44.6%) | 46.1% (5.0%) | 93.8% (13.4%) |
| Challenging (145) | 41.4% (38.6%) | 40.7% (6.9%) | 90.3% (18.6%) |

Training taught the tag format, not better SQL: answer accuracy is flat, and the SkyRL score rose because format failures went away. The model also stopped using the database: 0.07 tool calls per question, and 1,466 of 1,534 episodes are one turn. All 68 episodes that made a tool call fail format. SkyRL's `verify_format_and_extract` requires the text after every `</observation>` to start with `<think>`; 41 of the 68 have a `</think>` with no opening tag at that point. Since that rule scores any multi-turn answer −1, GRPO most likely learned to skip the tool. The cause was the turn layout, not the model's SQL: see "Turn layout" below.

## Fourth launch (2026-12-14): conversation layout, no gain

The same recipe with `generator.use_conversation_multi_turn=true`, trained again from the base model. Pod `lx9s3xt9k93c65`, 12:15–13:54 UTC (98 min, about $57). All 30 steps finished in about 79 minutes (about 2.6 minutes per step, the 7 Spider-dev evals included). The model kept querying the database (90.6% of Spider-dev answers at step 30, against 1.9% in the third launch), but BIRD dev answer accuracy stayed at 58.4% against the base model's 58.5%. Full numbers: [lab-log.md](lab-log.md#p2-fourth-launch-qwen3-4b-after-30-grpo-steps-in-the-conversation-layout).

## Fifth launch (2026-12-14): BIRD train, no gain

The fourth launch's recipe on BIRD train (`TRAIN_SET=bird`), trained from the base model for exactly 30 steps (`trainer.max_training_steps=30`, added to both training sets; on SkyRL-SQL-653 it changes nothing, since 6 epochs are 30 steps). Pod `cxoujzua7sk59a`, 14:17–16:01 UTC (104 min, $60.72). Runbook additions: copy `~/data/bird_train/train_filtered.parquet` from the Mac to `$BIRD_TRAIN_FILE` before `pod_setup.sh`, and run both scripts with `TRAIN_SET=bird`. SkyRL drops the 456 BIRD prompts over 6,000 tokens (8,318 left). BIRD dev answer accuracy was 58.0% against the base model's 58.5%; Spider dev stayed at 72–75%; 66–88% of each step's groups had all 5 samples tied, so GRPO learned from 8–22 prompts per step. Full numbers: [lab-log.md](lab-log.md#p2-fifth-launch-qwen3-4b-after-30-grpo-steps-on-bird-train).

## Turn layout (2026-12-14)

With `use_conversation_multi_turn=false`, every model turn and SQL result is appended to one assistant message. Qwen3-4B writes `<think>` only as the first token of an assistant message; after `</observation>` inside one, it writes `</think>` instead, so SkyRL's format check (`skyrl_gym/envs/sql/utils.py`, lines 38–41) fails every answer that ran a query. The base model's BIRD dev baseline and both training runs used that layout. With each observation in its own user message, the probability of `<think>` as the next token was 1.000 in 6 of 6 MLX tests.

```
false (before)   <|im_start|>assistant  <think>…</think><sql>…</sql>  <observation>…</observation>  </think>…   ✗
true  (now)      <|im_start|>assistant  <think>…</think><sql>…</sql><|im_end|>
                 <|im_start|>user       <observation>…</observation><|im_end|>
                 <|im_start|>assistant  <think>…                                                         ✓
```

What `use_conversation_multi_turn=true` changes in SkyRL v0.3.0 (read in `skyrl/train/generators/skyrl_gym_generator.py` and `config.py` at `f5bc3b7`):

| | Single message (`false`) | Conversation (`true`) |
|---|---|---|
| A turn that ends on a stop string | continues in the same message | `<\|im_end\|>` appended (`append_eos_token_after_stop_str_in_multi_turn`, default `true`); loss mask 0 on it, since the model did not generate it |
| A turn cut off at 3,000 tokens | continues | no `<\|im_end\|>`: the user turn follows directly |
| Observation tokens | the observation text, encoded bare | the chat template's rendering of one user message plus the next `<\|im_start\|>assistant\n`, cut from a fixed base conversation ("fixed-base approach"); loss mask 0 |
| Earlier turns' `<think>` text | kept | kept: tokens are appended, never re-rendered, so Qwen3's template does not strip earlier reasoning (that happens only with a custom chat template, unset here) |
| Reward | SkyRL's `SQLEnv` joins every turn and observation into one string and scores it | unchanged |
| Requirements | | `batched=false` and the vLLM backend, both already set |

Not changed: the system prompt. Upstream's conversation script suggests rewording the prompt to say results come back as user messages; the training data's prompt is kept so training, the baseline and the data agree. Each turn adds about 10 template tokens, far inside `max_input_length` 29,000.

`dbscout eval` matches this by default (`--turn-layout conversation`, recorded as `turn_layout` in each run's `manifest.json`): it renders the observation turn with the model's own chat template against SkyRL's base conversation, and closes a turn with the template's end-of-turn token unless the turn hit the token limit. A test checks that the resulting prompt tokenizes to exactly SkyRL's token ids for the real Qwen3-4B tokenizer. `--turn-layout single-message` reproduces the earlier baselines.

## Not checked without a GPU

- That `uv sync --frozen --extra fsdp` succeeds on the image (lock consistency was checked locally; wheels for CUDA 12.8 were not installed).
- Actual step time, memory headroom of `gpu_memory_utilization=0.7` with Qwen3-4B, and checkpoint and export sizes.
- Whether RunPod's pod-scoped key may delete its own pod over REST v2 (`DELETE /v2/pods/{id}` needs `pods:write`); the timer falls back to `runpodctl`. Test it once with a short deadline on a cheap pod.
- Training uses SkyRL's stock text2sql env, which opens databases writable; the pod runs as root, so the read-only file mode does not stop a write. SkyRL wraps each query in a transaction it rolls back, but `ATTACH` or `VACUUM INTO` could still create files. Same as upstream; option B would close it.
