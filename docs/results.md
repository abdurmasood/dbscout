# Results

## P2 fifth launch: Qwen3-4B after 30 GRPO steps on BIRD train

_Run 2026-12-14 on RunPod pod `cxoujzua7sk59a` (8× H100 SXM, secure cloud, AP-IN-1, $35.12/h), 14:17:15–16:01:21 UTC: 104 min; the balance fell $60.72. Setup 14 min (pod_setup.sh 11 min, including the 22.2 GB `data.zip` and unzipping BIRD train's 32.4 GB of databases in 2.5 min), training 78 min, BIRD dev scoring 10 min. Commit `906c4e8`, clean in both manifests. Run folder: `runs/qwen3-4b-small-run5-bird-20261214/` (gitignored); the model export and the batch dumps were not kept._

The fourth launch's recipe (conversation layout, batch 64, 5 samples per prompt, `logprobs=null`, Spider-dev eval before training and every 5 steps), trained from the base `Qwen/Qwen3-4B@1cfa9a72` on BIRD train instead of SkyRL-SQL-653: `TRAIN_SET=bird scripts/train/qwen3_4b_small.sh`. The training file is `train_filtered.parquet` from `build_bird_train.py` (8,774 questions, 69 databases, median 746 rows per table against SynSQL's 2). SkyRL dropped the 456 prompts over its 6,000-token prompt limit, leaving 8,318; 30 steps × 64 used 1,920 of them, each once. `trainer.max_training_steps=30` stopped it, with exports at steps 10, 20 and 30. The step-30 export was scored on BIRD dev with `dbscout eval --engine vllm` and the baseline's settings (conversation layout, 5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn, 64 in flight).

**Result: no gain.** Answer accuracy is 58.0% against the base model's 58.5% and the fourth launch's 58.4%, short of the ~61% bar. On the same questions, 76 flipped from wrong to right and 83 from right to wrong (against the fourth launch: 69 and 75).

| Split | Questions | Answer correct | SkyRL correct | SkyRL mean score | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **58.0%** (58.5% / 58.4%) | **57.6%** (58.0% / 57.3%) | +0.560 (+0.559 / +0.544) | **98.4%** (97.8% / 97.1%) | 1.12 (1.24 / 1.28) | 6.7% (5.9% / 5.3%) |
| Simple | 925 | 65.9% (66.3% / 66.3%) | 65.5% (65.6% / 65.1%) | +0.643 | 98.8% (98.3% / 97.8%) | 1.08 | 4.5% |
| Moderate | 464 | 47.4% (49.6% / 47.4%) | 47.2% (49.4% / 46.3%) | +0.455 | 98.3% (97.8% / 96.3%) | 1.17 | 9.2% |
| Challenging | 145 | 41.4% (37.2% / 43.4%) | 40.0% (37.2% / 42.8%) | +0.366 | 96.6% (95.2% / 95.2%) | 1.26 | 11.5% |

In brackets: base model ([conversation-layout baseline](#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)) / fourth launch. Flips against the base model by difficulty: simple +40 −43, moderate +23 −33, challenging +13 −7. Turns per question: 2.12 (2.24 / 2.28). 88.3% of questions run at least one query (89.4% / 97.9%): the BIRD-trained model queries about as often as the base model, not more. Scores: 883 questions scored 1.0, 627 scored 0.0 and 24 scored −1.0; 10 never give a `<solution>` (18 / 13). 5 transcripts contain a SQL timeout (4 / 4).

**Training reward was flat, and three quarters of the groups gave no signal.** The average reward moved between +0.48 and +0.72 for all 30 steps (mean +0.599 over steps 1–5, +0.615 over steps 26–30). A group is one prompt's 5 samples; when all 5 score the same, GRPO's advantage is 0 for each and the prompt adds nothing to the gradient. That was the case for 66–88% of the 64 groups at every step (74.8% on average; 72.5% over steps 1–5, 82.2% over steps 26–30), so each step learned from 8–22 prompts. Counted from the batch dumps on the pod with `scripts/train/zero_signal.py`. "All right ≥" subtracts the groups with no right sample (from pass@5) from the tied groups: at least that many tied groups were all right.

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reward | +0.581 | +0.581 | +0.631 | +0.575 | +0.625 | +0.594 | +0.481 | +0.597 | +0.566 | +0.653 |
| Tied groups | 43 (67%) | 48 (75%) | 44 (69%) | 46 (72%) | 51 (80%) | 44 (69%) | 48 (75%) | 49 (77%) | 42 (66%) | 55 (86%) |
| All right ≥ | 27 | 29 | 29 | 25 | 32 | 27 | 24 | 30 | 23 | 37 |
| **Step** | **11** | **12** | **13** | **14** | **15** | **16** | **17** | **18** | **19** | **20** |
| Reward | +0.628 | +0.537 | +0.575 | +0.534 | +0.509 | +0.662 | +0.641 | +0.509 | +0.547 | +0.644 |
| Tied groups | 47 (73%) | 50 (78%) | 49 (77%) | 51 (80%) | 43 (67%) | 46 (72%) | 50 (78%) | 46 (72%) | 46 (72%) | 47 (73%) |
| All right ≥ | 32 | 27 | 29 | 27 | 22 | 32 | 35 | 24 | 26 | 31 |
| **Step** | **21** | **22** | **23** | **24** | **25** | **26** | **27** | **28** | **29** | **30** |
| Reward | +0.500 | +0.581 | +0.556 | +0.619 | +0.662 | +0.616 | +0.559 | +0.603 | +0.575 | +0.722 |
| Tied groups | 47 (73%) | 42 (66%) | 43 (67%) | 51 (80%) | 46 (72%) | 50 (78%) | 53 (83%) | 52 (81%) | 56 (88%) | 52 (81%) |
| All right ≥ | 22 | 25 | 22 | 34 | 31 | 31 | 29 | 32 | 32 | 38 |

The fourth launch's tied-group share can't be computed from what was copied back: its batch dumps stayed on the pod, and the log and tensorboard keep only per-step averages (reward, pass@5), not per-sample rewards.

**Spider dev (the in-training eval, 1,034 questions) stayed flat.** "Ran a query" means the answer contains at least one SQL result.

| After step | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Share scoring 1.0 | 73.6% | 73.3% | 71.8% | 73.4% | 74.7% | 74.1% | 73.4% |
| Mean score | +0.725 | +0.727 | +0.709 | +0.719 | +0.741 | +0.734 | +0.726 |
| Ran a query | 782 (75.6%) | 794 (76.8%) | 828 (80.1%) | 835 (80.8%) | 803 (77.7%) | 788 (76.2%) | 737 (71.3%) |

**Step time** was about the same as the fourth launch despite BIRD's larger databases and longer prompts: 113 s per step without an eval (median 108 s; fourth launch 117 s, median 116 s), 138 s on average with evals and saves (145 s). Training took 78 min (80 min).

**SQL time limits (skyrl-gym 0.4.0).** Each `<sql>` call the model makes is cut at 5 s (`skyrl_gym/tools/sql.py`, `timeout=5`, via `sqlite3`'s `conn.interrupt()`); grading runs the model's final SQL and the correct SQL with 30 s each (`envs/sql/utils.py`, `calculate_reward_single`). SkyRL runs environment steps in a pool of 32 threads (`generator.max_env_workers`), so one slow query holds one thread, not the step. On the pod, a self-join on BIRD's largest table (`language_corpus.biwords`, 129M rows) came back as "SQL Timeout" after 5.0 s (`check_bird_train.py`). One gap, measured on the Mac: the time to format a result is not limited, but it only follows a query that finished within 5 s. The largest result that fits (3M rows) took 5.7 s in all and 3.2 GB of memory.

## P2 fourth launch: Qwen3-4B after 30 GRPO steps in the conversation layout

_Run 2026-12-14 on RunPod pod `lx9s3xt9k93c65` (8× H100 SXM, secure cloud, EUR-NO-2, $35.12/h), 12:15:47–13:53:51 UTC: 98 min, about $57 at the hourly rate (the balance fell $55.72 by the time the pod was deleted). Setup 4 min, training 79 min, BIRD dev scoring 10 min. Commit `2fcdc25` (the manifests say dirty: only `scripts/train/env.sh`'s file mode, changed by a `chmod +x` on the pod). Run folder: `runs/qwen3-4b-small-run4-20261214/` (gitignored); the model export was not kept._

The recipe of the third launch ([qwen3-small-run.md](qwen3-small-run.md)) with the turn-layout fix: trained from the base `Qwen/Qwen3-4B@1cfa9a72`, not from an earlier export, on `train_filtered.parquet` (359 questions), batch 64, 30 steps, `generator.use_conversation_multi_turn=true`, `logprobs=null`, Spider-dev eval before training and every 5 steps. The final export (`global_step_30`) was scored on BIRD dev on the same pod with `dbscout eval --engine vllm`, using the baseline's settings: conversation layout, 5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn, 64 questions in flight.

**Result: no gain.** Answer accuracy is 58.4% against the base model's 58.5%, well short of the ~61% needed to call a gain real (2 standard errors). On the same questions, 77 flipped from wrong to right and 78 from right to wrong. Unlike the third launch, the model kept using the database: 97.9% of questions run at least one query, against 89.4% for the base model.

| Split | Questions | Answer correct | SkyRL correct | SkyRL mean score | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **58.4%** (58.5%) | **57.3%** (58.0%) | +0.544 (+0.559) | **97.1%** (97.8%) | 1.28 (1.24) | 5.3% (5.9%) |
| Simple | 925 | 66.3% (66.3%) | 65.1% (65.6%) | +0.629 (+0.639) | 97.8% (98.3%) | 1.19 (1.17) | 3.6% (4.2%) |
| Moderate | 464 | 47.4% (49.6%) | 46.3% (49.4%) | +0.427 (+0.472) | 96.3% (97.8%) | 1.38 (1.29) | 7.4% (8.5%) |
| Challenging | 145 | 43.4% (37.2%) | 42.8% (37.2%) | +0.379 (+0.324) | 95.2% (95.2%) | 1.59 (1.50) | 7.4% (7.4%) |

Base model in brackets ([conversation-layout baseline](#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)). Turns per question: 2.28 (2.24). Scores: 879 questions scored 1.0, 611 scored 0.0 and 44 scored −1.0 (890 / 611 / 33 for the base model); 13 never give a `<solution>` (18). The challenging gain (+6.2 points on 145 questions) is about 1.1 standard errors, so it is not clearly real.

**Training reward was flat from the start.** The average reward was +0.634 at step 1 and moved between +0.48 and +0.69 for all 30 steps (mean +0.552 over steps 1–5, +0.584 over steps 26–30). The third launch started at −0.756 because of the format penalty, so most of its rise was the model learning the format; here there was no format to learn. Grad norm stayed at 0.24–0.29 and no step failed.

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Reward | +0.634 | +0.513 | +0.578 | +0.481 | +0.553 | +0.494 | +0.600 | +0.547 | +0.497 | +0.588 |
| **Step** | **11** | **12** | **13** | **14** | **15** | **16** | **17** | **18** | **19** | **20** |
| Reward | +0.647 | +0.528 | +0.594 | +0.597 | +0.481 | +0.541 | +0.550 | +0.525 | +0.550 | +0.544 |
| **Step** | **21** | **22** | **23** | **24** | **25** | **26** | **27** | **28** | **29** | **30** |
| Reward | +0.694 | +0.494 | +0.522 | +0.503 | +0.609 | +0.653 | +0.591 | +0.547 | +0.494 | +0.634 |

**Spider dev (the in-training eval, 1,034 questions): the model kept querying, and accuracy stayed flat.** "Ran a query" means the answer contains at least one SQL result (`</observation>`).

| After step | 0 | 5 | 10 | 15 | 20 | 25 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ran a query, this launch | 760 (73.5%) | 787 (76.1%) | 847 (81.9%) | 874 (84.5%) | 929 (89.8%) | 927 (89.7%) | 937 (90.6%) |
| Ran a query, third launch | 795 (76.9%) | 140 (13.5%) | 28 (2.7%) | 28 (2.7%) | 28 (2.7%) | 18 (1.7%) | 20 (1.9%) |
| Share scoring 1.0, this launch | 74.6% | 72.3% | 72.6% | 73.5% | 74.2% | 74.0% | 73.6% |
| Mean score, this launch | +0.741 | +0.716 | +0.719 | +0.724 | +0.735 | +0.728 | +0.722 |

In the conversation layout the base model already scores 74.6% on Spider dev before any training, the same as the third launch reached after 30 steps. The layout fix did what it was meant to do: queries are no longer punished, and training pushed the model towards more of them. But 30 steps at batch 64 did not make the SQL any better on either Spider dev or BIRD dev. Not checked: how many training groups had all 5 samples scoring the same, which would give GRPO no signal (the batch dumps stayed on the pod).

## P0 baseline, conversation layout: base Qwen3-4B on BIRD dev

_Run 2026-12-14 on RunPod: one RTX 4090 (US-IL-1), vLLM 0.35.0, 32 questions in flight, 56 min for all 1,534 questions. Commit `17263de`, model `Qwen/Qwen3-4B@1cfa9a72`, `turn_layout: conversation` in the manifest. Run folder: `runs/qwen3-4b-bird-dev-vllm-multiturn/` (gitignored). Pod cost about $1.75 at $0.89/h: 93 min on this pod (7 min setup, 56 min eval, 28 min idle before it was deleted), plus 25 min on a first pod in the UK, deleted because PyPI downloads there ran at 0.25 MB/s._

The same harness and sampling as the single-message baseline below (5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn), with one change: each SQL result goes back to the model as its own user message, built with Qwen3's chat template, and each model turn is closed with `<|im_end|>`. That is what SkyRL feeds the model with `generator.use_conversation_multi_turn=true`, which training now uses ([qwen3-small-run.md, "Turn layout"](qwen3-small-run.md#turn-layout-2026-12-14)). The single-message baseline put every turn and result in one assistant message.

| Split | Questions | Layout | Answer correct | SkyRL correct | SkyRL mean score | Format OK | Avg tool calls | Avg turns | Invalid SQL |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | conversation | **58.5%** | **58.0%** | +0.559 | **97.8%** | 1.24 | 2.24 | 5.9% |
| | | single message | 56.4% | 5.2% | −0.842 | 10.6% | 1.39 | 2.39 | 8.4% |
| Simple | 925 | conversation | 66.3% | 65.6% | +0.639 | 98.3% | 1.17 | 2.17 | 4.2% |
| | | single message | 65.1% | 5.1% | −0.870 | 7.9% | 1.37 | 2.37 | 5.7% |
| Moderate | 464 | conversation | 49.6% | 49.4% | +0.472 | 97.8% | 1.29 | 2.29 | 8.5% |
| | | single message | 44.6% | 5.0% | −0.817 | 13.4% | 1.39 | 2.39 | 13.3% |
| Challenging | 145 | conversation | 37.2% | 37.2% | +0.324 | 95.2% | 1.50 | 2.50 | 7.4% |
| | | single message | 38.6% | 6.9% | −0.745 | 18.6% | 1.52 | 2.52 | 9.5% |

Scores: 890 questions scored 1.0, 611 scored 0.0 and 33 scored −1.0 (bad format; 18 of them never give a `<solution>`).

- **The format failure was the layout.** After a SQL result the model now opens `<think>` 1,897 times out of 1,909 (99.4%); in the single-message run it did 0 times out of 2,144. Format OK among questions that ran SQL: 97.6%, against 0.0%.
- **The SkyRL score now tracks answer accuracy** (58.0% vs 58.5%) instead of format (5.2%). This, not 5.2%, is the base model's score to beat.
- **Answer accuracy is about the same:** 58.5% vs 56.4%, a gap of 1.6 standard errors (one standard error ≈ 1.3 points), so not clearly real. Sampling is random in both runs.
- Slightly fewer tool calls (1.24 vs 1.39); the same share of questions makes at least one (89.4% in both). 4 transcripts contain a SQL timeout (5 before).

**Example** (`bird-dev-439`, "set name of set code ALL"; the same question, answer and SQL in both runs). Single message, scored −1:

```
<sql>SELECT name FROM sets WHERE code = 'ALL';</sql>

<observation>        0
Alliances
<reminder>You have 4 turns left to complete the task.</reminder></observation>

</think>

<solution>SELECT name FROM sets WHERE code = 'ALL';</solution>
```

Conversation layout, scored 1.0:

```
<sql>SELECT name FROM sets WHERE code = 'ALL';</sql>

<observation>        0
Alliances
<reminder>You have 4 turns left to complete the task.</reminder></observation>

<think>
Okay, let me process this. The user asked for the set name corresponding to the set code "ALL". I executed the SQL query SELECT name FROM sets WHERE code = 'ALL'; and the observation returned "Alliances". That seems to be the correct answer. [...]
</think>

<solution>SELECT name FROM sets WHERE code = 'ALL';</solution>
```

Reproduce the single-message numbers with `dbscout eval --turn-layout single-message`.

## P0 baseline, single-message layout: base Qwen3-4B on BIRD dev

_Run 2026-12-14 on RunPod: one RTX 4090, vLLM 0.35.0, 32 questions in flight, 40 min for all 1,534 questions. Commit `12b2aa5`, model `Qwen/Qwen3-4B@1cfa9a72`. Turn layout: single message (every turn and SQL result in one assistant message; the code had no other layout then, so the manifest has no `turn_layout` field). Superseded by the conversation-layout run above._

Harness: SkyRL's text2sql environment (skyrl-gym 0.4.0), SkyRL's system prompt, 5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn. Same harness and sampling as the Mac (MLX) run, which was stopped after 17 questions.

| Split | Questions | SkyRL correct | SkyRL mean score | Answer correct | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **5.2%** | −0.842 | **56.4%** | 10.6% | 1.39 | 8.4% |
| Simple | 925 | 5.1% | −0.870 | 65.1% | 7.9% | 1.37 | 5.7% |
| Moderate | 464 | 5.0% | −0.817 | 44.6% | 13.4% | 1.39 | 13.3% |
| Challenging | 145 | 6.9% | −0.745 | 38.6% | 18.6% | 1.52 | 9.5% |

- **SkyRL correct**: the share of questions that score 1.0 (right answer and right format). The best possible score is 99.87%: two questions' correct SQL runs past SkyRL's 30 s grading limit.
- **Answer correct**: the final SQL returns the correct results, whatever the format.
- **Invalid SQL**: SQL calls that errored or timed out, out of all SQL calls.

Scores: 80 questions scored 1.0, 82 scored 0.0 and 1,372 scored −1.0 (bad format).

### Why the format check fails

Of the 1,372 transcripts that fail SkyRL's format check, 1,335 have the same cause: after a SQL result (`</observation>`), the model goes on without opening a new `<think>` block. It usually writes a stray `</think>` and then its answer. SkyRL requires every turn after an observation to start with `<think>`. The other 37 transcripts never give a `<solution>`.

The base model gets the answer right 56.4% of the time but scores only 5.2%, because SkyRL's score counts both answer and format. The cause turned out to be the single-message layout, not the model: Qwen3-4B writes `<think>` only at the start of an assistant message. With each SQL result in its own user message the model opens `<think>` after 99.4% of results (run above).

### Mac (MLX) and GPU (vLLM) on the same questions

The Mac run used the same commit's harness and settings but stopped after 17 questions. Sampling is random in both runs, so individual questions can differ.

| Questions | Run | Answer correct | Format OK | SkyRL 1.0 | Tool calls |
|---|---|---:|---:|---:|---:|
| First 7 | Mac | 4 | 1 | 0 | 6 |
| First 7 | GPU | 4 | 0 | 0 | 11 |
| First 17 | Mac | 8 | 4 | 1 | 14 |
| First 17 | GPU | 8 | 3 | 1 | 19 |

### Differences from the Mac harness

| | Mac run | GPU run |
|---|---|---|
| Engine | MLX (mlx-lm 0.32.2, mlx 0.32.5), one question at a time | vLLM 0.35.0 on an RTX 4090, 32 questions in flight |
| transformers (renders the chat template) | 5.27.1 | 5.25.1, the latest vLLM allows |
| numpy (pandas renders SQL results with it) | 2.4.6 | 2.3.5, the latest vLLM allows |
| Python, SQLite, skyrl-gym, pandas | 3.11.14, 3.50.4, 0.4.0, 3.1.2 | same |
| top-k | off (MLX's default) | off, sent with every request; vLLM would otherwise take 20 from Qwen3's `generation_config.json` |
| Record order in `episodes.jsonl` | question order | the order questions finished |

SkyRL's SQL time limits (5 s per tool call, 30 s for grading) measure wall-clock time, so running 32 questions at once could push a slow query over the limit. That happened rarely: 5 of the 1,534 transcripts contain a SQL timeout.
