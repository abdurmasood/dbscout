# Implementation Plan

_Last updated: 2026-12-13_

Train Qwen3-4B with multi-turn RL into an agent that explores a database with SQL and answers questions about it. Reproduce a known-good recipe first, then change one thing at a time.

```
P0 Baseline (Mac) → P1 Reproduce SkyRL-SQL → P2 Swap to Qwen3-4B → P3 Scale data → P4 Improve → P5 Ship
```

## Decisions

| Area | Choice | Why |
|---|---|---|
| Base model | Qwen3-4B | Strong small open model; same size as Native mini (76.86% on BIRD test) |
| RL framework | SkyRL (`skyrl-train` + `skyrl-gym`) | Built for multi-turn agents that use tools; ships a text-to-SQL recipe and environment |
| Algorithm | GRPO | Needs no critic model; SkyRL's default for this kind of task |
| Harness | Schema in the prompt; agent explores values with a SQL tool | Table discovery is free information; value exploration is where answers go wrong |
| Reward | Execution match: the final SQL's results equal the correct results | Correct SQL can be written many ways, so compare results, not text |
| Primary metric | Execution accuracy on BIRD dev | Standard benchmark; BIRD test is hidden |
| Method | Reproduce first, then change one variable per run | RL fails silently; a known-good reference isolates the bugs |

## Phases

### P0: Baseline (Mac)

Measure the untrained model through the same harness that training will use.

- [ ] Read the SkyRL docs: the new-environment tutorial and the multi-turn text2sql walkthrough
- [ ] Download the training data: `hf download NovaSky-AI/SkyRL-SQL-653-data-newfmt --local-dir $HOME/data/sql --repo-type dataset`
- [ ] Download the databases (22.2 GB, includes BIRD, Spider and SynSQL): `hf download seeklhy/OmniSQL-datasets data.zip --repo-type dataset --local-dir $HOME/data/sql/db_files/`
- [ ] Check whether `skyrl-gym` installs on macOS. If it doesn't, copy its text2sql prompt and tool format exactly.
- [ ] Run Qwen3-4B (via MLX) through the text2sql environment on BIRD dev (~1.5k questions)
- [ ] Record execution accuracy, average tool calls, invalid-SQL rate, and a per-difficulty breakdown

**Done when:** baseline numbers are recorded in `docs/results.md`.

### P1: Reproduce SkyRL-SQL (cloud GPUs)

Prove the training setup works before changing anything.

- [ ] Rent GPUs (count taken from `run_sql_fsdp.sh`; still to be checked)
- [ ] `git clone --recurse-submodules https://github.com/NovaSky-AI/SkyRL`, then `uv sync --extra fsdp` (CUDA 12.8)
- [ ] Set `DB_PATH` and run `examples/train/text_to_sql/run_sql_fsdp.sh` **unmodified**. The docs say `examples/text_to_sql/`, which is the wrong path.
- [ ] Compare against the reference W&B report

**Done when:** the reward curve and eval score match the reference within run-to-run noise.

### P2: Swap to Qwen3-4B

- [ ] Change only the base model path
- [ ] Evaluate on BIRD dev with the P0 harness

**Done when:** BIRD dev execution accuracy is clearly above the P0 baseline (set the exact margin after P0).

### P3: Scale data

- [ ] BIRD train: run each correct SQL and drop examples that fail or return nothing (BIRD has known wrong labels)
- [ ] Add a SynSQL subset (check its license)
- [ ] Difficulty filter: sample the base model 8 times per question and keep questions it gets right 1–7 times. Questions it always or never solves give no learning signal.
- [ ] Hold out a set of databases from training entirely
- [ ] Check that no BIRD dev questions or databases leak into training

**Done when:** dev accuracy rises, and accuracy on held-out databases stays close to overall accuracy.

### P4: Improve

- [ ] Tool-call cap plus a small penalty for each call
- [ ] Try per-turn progress rewards (see Progress-SQL)
- [ ] Postgres: a Postgres environment, training data and an evaluation set

**Done when:** the model uses fewer tool calls at equal or better accuracy, and has a Postgres eval score.

### P5: Ship

- [ ] Weights on Hugging Face, with a model card containing the eval results
- [ ] MLX and GGUF quantized builds; measure how much accuracy quantization costs
- [ ] An MCP server exposing `ask_database(question)` over a read-only connection
- [ ] A write-up of the method, results and limitations

**Done when:** someone outside the project runs it on their own database.

## Rules (every phase)

| Rule | Why |
|---|---|
| Never train on BIRD dev | It's the test set |
| Harness identical in training and evaluation (prompt, tool, turn limit) | Otherwise the learned behavior breaks and comparisons mean nothing |
| One variable per run | So the cause of any change is clear |
| Log every run: config, git commit, dataset hash, metrics | So runs can be reproduced |
| Read-only database access, always | Model output never gets write access |

## Findings from the SkyRL-SQL-653 dataset

| Finding | Impact |
|---|---|
| Tool protocol uses tags: `<think>`, `<sql>…</sql>` (tool call), `<observation>…</observation>` (result), `<solution>…</solution>` (final answer) | The harness must use these exact tags |
| Observations are box-drawn tables, cut at 50 rows | `run_sql`'s pipe-separated output must be changed to match (step 6) |
| The schema in the prompt includes example values for each column | Confirms the schema-in-prompt decision |
| `train.parquet`: 653 rows, all SynSQL. `validation.parquet`: 1,034 rows, all Spider dev | P1's reference comparison is on Spider dev, not BIRD |
| The system message keeps `{db_details}` placeholders unfilled; the values go in the user message | Copy it exactly; this is the format training used |
| Some correct SQL depends on the current date (`strftime('now')`) | Expected results drift over time; filter these in P3 |
| BIRD dev hints go in the `{external_knowledge}` slot (132 of 653 SkyRL training rows use that slot); OmniSQL instead merges them into the question | We follow SkyRL's slot, since that's what training sees |
| 1,532 of 1,534 BIRD dev correct queries score 1.0 against themselves. `bird-dev-518` and `bird-dev-701` run for over 60 s and exceed SkyRL's 30 s grading timeout. | Best possible BIRD dev score in this setup is 99.87%; report scores against this ceiling |

## Open questions (resolve before P1)

| Question | Where to look |
|---|---|
| GPU count and base model in the SkyRL SQL script | `examples/train/text_to_sql/run_sql_fsdp.sh` |
| How a SkyRL-Gym environment is written (methods, reward format) | docs.skyrl.ai, under tutorials/new_env |
| Max turns and reward function in the SQL recipe | docs.skyrl.ai, under examples/multi_turn_text2sql |
| Whether `skyrl-gym` runs on macOS | `pip install skyrl-gym` locally |
| Whether Qwen3-4B is supported | The supported-models page on docs.skyrl.ai |
| GPU budget per phase | Price after P1's GPU count is known |

## Risks

| Risk | Mitigation |
|---|---|
| Training on BIRD dev by accident (the database bundle includes it) | Explicit dedupe check in P3 |
| Reward hacking (excess queries, huge result sets) | Tool-call cap, exact result-set match |
| Baseline harness differs from the training harness | Use SkyRL's environment for both |
| Overfitting to the training databases | Held-out database split |
| Good on BIRD (SQLite), weak on real Postgres | Postgres work in P4 |

## References

- [SkyRL](https://github.com/NovaSky-AI/SkyRL) · [text_to_sql example](https://github.com/skyrl-project/SkyRL/tree/main/examples/train/text_to_sql) · [sql.md](https://github.com/skyrl-project/SkyRL/blob/main/examples/train/text_to_sql/sql.md)
- [SkyRL-SQL-653 dataset](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt) · [OmniSQL databases](https://github.com/RUCKBReasoning/OmniSQL/blob/main/train_and_evaluate/README.md)
- [SkyRL-SQL W&B report](https://wandb.ai/sky-posttraining-uc-berkeley/skyrl-sql/reports/SkyRL-SQL---VmlldzoxMzM0MTAyMw)
- [Train SQL Data Agent with Multi-Turn RL (NeurIPS 2025)](https://neurips.cc/virtual/2025/128018) · [Progress-SQL](https://arxiv.org/pdf/2606.06825)
- [Native mini on BIRD](https://usenative.ai/blog/native-mini-bird)
