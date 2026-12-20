Full record of every run. The short version is [results.md](results.md).

# Results

## P2 SQaLe-2 screen: base Qwen3-4B on 498 SQaLe-2 questions, one per database, 5 samples each

_Draft. Run 2026-12-20 on RunPod: one RTX 4090 pod (secure cloud, $0.89/h, `dbscout-sqale2-screen`, id `2e4v4ngiyfvgzb`), 05:43–07:08 UTC (10:43 am–12:08 pm PKT), 84 min; the balance fell $1.24. The pod was then terminated. Commit `3e7cae7`, clean in the manifest. Run folder: `runs/sqale2-screen-20261220/` (gitignored). Kept questions: `~/data/sqale2/sqale2_sample500_learnable.parquet` (189 rows, sha256 `61a98e97…`)._

Should dbscout train on SQaLe-2? [SQaLe-2](https://huggingface.co/datasets/trl-lab/SQaLe-2-text-to-SQL-Queries) (trl-lab, MIT) has 177,377 questions on 9,259 databases whose rows an LLM generated. The rule set beforehand: train on it if 15% or more of its questions are learnable (their 5 samples score differently under gym v1). Below that, stay with real-data sets.

**Data.** The databases come as DDL plus JSON rows in parquet, 160 row groups of about 57 databases each (3.85 GB for train). `scripts/train/fetch_sqale2.py` drew 10 row groups (seed 20261220) and downloaded only those (552 databases, 246 MB) and the train questions without their 7 rephrasings (80 MB). Each row group spreads over the whole schema-id range. `scripts/train/build_sqale2_screen.py` built the databases as SQLite with the SQaLe library's own rules (`dbscout.data.sqale`, standard library only) in SkyRL's synsql layout, so the eval and the gym run unchanged. It picked one question per database with a usable `verbose` phrasing (seeded), drew 500 databases, and ran each correct SQL as the grader does (30 s limit). Only the train split was used; SQaLe's test split stays clean.

| Check on the 500 drawn questions | Count |
|---|---:|
| Databases like BIRD dev's 11 or the 10 held-out (Spider's Jaccard rule, or half of a reference's table and column names inside) | 0 excluded |
| Correct SQL errors | 0 |
| Correct SQL times out at 30 s | 0 |
| Correct SQL returns no rows | 2 (1 kept and flagged, 1 also date-dependent) |
| Correct SQL reads today's date (dropped) | 2 |
| Stored SQaLe result reproduced | 499 |
| Median rows per table (59,312 tables, 3,170 empty) | 65 |
| Median tables per database | 110.5 |

**Prompt.** With the whole schema, as the Spider and BIRD prompts have, the median prompt is 18,310 tokens (p90 35,313, max 67,097). Only 64 of 500 fit SkyRL's 6,000-token limit, and some exceed vLLM's 40,960. So each prompt holds only the question's `relevant_tables`: the subschema SQaLe generated the question from, a median of 5 tables. The whole database stays queryable. Prompts then have a median of 1,488 tokens, and 499 of 500 fit (one has 7,008). Everything else is the Spider pilot's: same system prompt, 6 turns, 5 samples, temperature 0.6, top-p 0.95, 3,000 tokens a turn, 32 in flight. The manifest differs from the pilot's only in commit and question file.

**`relevant_tables` hints at the answer.** The correct SQL reads a median of 2 tables (SQLite's authorizer). `relevant_tables` holds every one of them in 497 of 500 questions, and exactly them in 78 (15.6%). So the prompt narrows about 110 tables to about 5 that include the answer's. BIRD dev's prompts hold the whole database. In this sample the hint does not change the kept share: 29 of 78 (37.2%) where `relevant_tables` is exactly the answer's tables, 160 of 420 (38.1%) where it has extra tables. A whole-schema prompt was not measured and would likely make more questions all-wrong.

| 5 samples under gym v1 | Questions | Share | Spider pilot | Spider full | BIRD screen |
|---|---:|---:|---:|---:|---:|
| All 5 exact right (1.0) | 240 | 48.2% | 68.2% | 69.9% | 48.5% |
| All 5 score 0 | 38 | 7.6% | 4.2% | 3.5% | 16.8% |
| All 5 tied at one partial score | 31 | 6.2% | 7.5% | 8.0% | 4.7% |
| All 5 −1 | 0 | 0.0% | 0.0% | 0.0% | 0.0% |
| **1–4 exact right** | **114** | 22.9% | 18.0% | 15.4% | 21.9% |
| **0 exact right, differing partial credit** | **75** | 15.1% | 2.0% | 3.2% | 8.0% |
| **Kept** | **189** | **38.0%** | **20.0%** | **18.5%** | **29.9%** |

38.0% kept (95% interval 33.7–42.2%) clears the 15% bar, and so does the strict count of 1–4 exact right alone (22.9%). Projected to all 177,377 questions, that is about 67,300 learnable questions (59,800–74,900); to the 169,277 train questions, about 64,200. Partial credit keeps far more questions here than on Spider or BIRD (15.1%): 552 of 2,490 attempts are near misses, which share rows with the correct answer after aligning columns. Kept by difficulty: simple 22.5%, moderate 40.0%, hard 59.8%. Under skyrl-gym's scores, 144 questions are mixed (28.9%). The one kept question whose correct SQL returns no rows (index 207) scored 1, 1, 0, 1, 1: any empty answer counts as right there.

Over all 2,490 attempts: answer correct 59.4% (BIRD train 60.6%, Spider 79.0%), format OK 97.8% (56 attempts fail it; no question failed all 5), 1.27 queries and 2.27 turns per attempt. Gym v1 outcomes: 1,476 exact, 552 near miss, 166 no rows, 165 wrong rows, 78 SQL error, 39 no answer, 14 bad format; mean reward +0.624. 17 attempts mention a timeout. Replay found 0 observation mismatches and 0 SkyRL reward differences.

**Time and cost.** Setup took 6 min, including 1 min waiting for the 227 MB database upload. The 2,490 attempts took 77 min with 32 in flight (1.9 s each; median 41 s per attempt), about twice the Spider pilot's 0.9 s. The pod ran 84 min for $1.24, against an estimate of $1.2–1.6. No pod idled: the log's last line is `EXIT`, and the pod was terminated a minute after it.

## Behaviour check: what RL changed in how the model answers

_Run 2026-12-17 on the Mac, $0: it reads the saved BIRD dev episodes of three runs and runs no model or SQL. Script: [`scripts/eval/rl_behaviours.py`](../scripts/eval/rl_behaviours.py). Output folder: `runs/rl-behaviours-20261217/` (gitignored)._

```sh
uv run python scripts/eval/rl_behaviours.py --out runs/rl-behaviours-20261217 \
    base=runs/qwen3-4b-bird-dev-vllm-multiturn \
    saved=runs/qwen3-4b-heldout-db-run9-20261216/qwen3-4b-heldout-db-run9-step70-bird-dev \
    seed42=runs/qwen3-4b-heldout-db-run8b-20261216/qwen3-4b-heldout-db-run8b-step70-bird-dev
```

The runs: the base model ([conversation-layout baseline](#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)), run 9 (the saved model, seed 9) and run 8b (the same training, seed 42). The script first checks that each run's episodes give its headline above (answer correct, share running at least one query, count scored −1) and stops if not; all three match.

**Result: RL changed one thing. The model now runs a query and submits the query that returned rows.** Final answers that were never run fell from 22.1% to 10.3%, and questions with no query fell from 10.9% to 1.1%, by about the same amount in both seeds. Fixing after an SQL error and retrying after zero rows did not measurably change.

| Measure | Base | Run 9 (saved) | Run 8b | Run 9 change, points (SE) |
|---|---:|---:|---:|---:|
| Final SQL = a query it ran that returned rows (of answers) | 75.9% (1,151/1,516) | 86.2% (1,317/1,527) | 86.6% (1,321/1,525) | +10.3 (1.4) |
| Final SQL = a query that ran but gave only 0 rows or an error | 2.0% (30) | 3.4% (52) | 2.5% (38) | +1.4 (0.6) |
| Final SQL never run before | 22.1% (335) | 10.3% (158) | 10.9% (166) | −11.8 (1.3) |
| No query run (of 1,534 questions) | 10.9% (167) | 1.1% (17) | 1.4% (22) | −9.8 (0.8) |
| One query | 72.2% (1,107) | 84.7% (1,299) | 83.4% (1,279) | +12.5 (1.3) |
| Three or more queries | 6.4% (98) | 4.8% (74) | 4.5% (69) | −1.6 (0.7) |
| Hit an SQL error while exploring | 6.2% (95) | 6.5% (100) | 6.7% (103) | +0.3 (0.7) |
| of those, the next query ran without error | 88.4% (84/95) | 81.0% (81/100) | 91.3% (94/103) | −7.4 (5.1) |
| Got zero rows while exploring | 4.6% (70) | 4.4% (68) | 4.9% (75) | −0.1 (0.4) |
| of those, it ran another query | 61.4% (43/70) | 60.3% (41/68) | 76.0% (57/75) | −1.1 (8.3) |
| Accuracy when the final SQL returned rows while exploring | 63.5% (731/1,151) | 63.8% (840/1,317) | 64.0% (846/1,321) | +0.3 (1.9) |

Run 8b's changes are close to run 9's: +10.7 (1.4) for final SQL that returned rows, −11.2 (1.3) never run, −9.5 (0.8) no query, +11.2 (1.2) one query, −1.9 (0.7) three or more. The error and zero-row rows rest on 68 to 103 episodes, so their SE is 4 to 8 points and only a change of about 9 to 17 points would show. The full table, with accuracy per group, is the script's `behaviours.md`.

**Where the gain comes from.** Accuracy inside each group did not move; more answers fell in the better group. On the 335 questions where the base model's final SQL was never run, run 9 answered 274 with a query that had returned rows, and on those it is right 154 times against the base model's 141.

**Example, `bird-dev-1188`.** Both models ran the same two queries: the first failed (`no such function: YEAR`), the second used `strftime('%Y', Birthday)` and returned 9 IDs. The base model then submitted an edited, never-run query (`SELECT COUNT(*), ID …`) and was wrong. Run 9 submitted the query it had run and was right.

**Definitions.**

- Episodes are split into turns and results with `dbscout.gym.replay.split_transcript`. The split's turns, results and errors equal each record's `turns`, `tool_calls` and `sql_errors` in all 4,602 episodes; the script stops otherwise.
- An exploring query is a turn whose result is a query result (the turn's first `<sql>` block). Turns that got skyrl-gym's "Your previous action is invalid" hint are not counted.
- A result is an error if it starts `Error executing SQL` or `SQL Timeout`, zero rows if it is pandas' empty DataFrame, and rows otherwise.
- The final SQL matches an exploring query after lowercasing, collapsing whitespace and dropping trailing semicolons. "Of answers" counts episodes with a final `<solution>`: 1,516, 1,527 and 1,525.
- SE is paired by question when the measure covers all 1,534 questions, and a two-proportion SE otherwise. A behaviour counts as trained in when the change is over 2 SE and run 8b's change has the same sign.

**Limits.**

- The episodes record the final SQL's own result only when the model had already run that exact SQL. For final SQL that was never run, they do not say whether it errors or returns rows.
- Lowercasing also folds string literals, so two queries that differ only in a literal's case count as the same.
- In 4 base and 2 run 9 episodes the model wrote `<solution>` in its thinking, so the recorded final SQL is that text. All are scored −1; they count as never run.
- Two small rows also pass the 2 SE rule but are not counted as behaviours: final SQL that ran but gave only 0 rows or an error (+1.4, SE 0.6; run 8b +0.5, SE 0.5), and final SQL known to error (2 to 10 answers; run 8b 2 to 3, too few for the SE to mean much). Both follow from the main change: the model now submits queries it ran, so a few more of those are failed ones.
- One sample per question, BIRD dev only.

## P2 ninth launch: run 8b again with a new seed (run 9): BIRD dev 60.3%

_Run 2026-12-16 on RunPod pod `t8a67prosbg8hl` (`dbscout-run9`, 8× H100 SXM, secure cloud, AP-IN-2, $35.12/h), 07:49:00–12:15:14 UTC (12:49–5:15 pm PKT): 266.2 min, $155.83. Created on the first try. Commit `da0e19b`, clean. Run folder: `runs/qwen3-4b-heldout-db-run9-20261216/` (gitignored). **The trained models were kept** (not uploaded anywhere): `~/data/models/qwen3-4b-heldout-db-run9-step70/` (the one scored on BIRD dev) and `~/data/models/qwen3-4b-heldout-db-run9-step20/`; each file's SHA-256 was checked against the pod's before the pod was terminated._

This repeats [run 8b](#p2-eighth-launch-option-b-qwen3-4b-on-bird-plus-spider-checked-on-held-out-databases-bird-dev-606) to see whether its BIRD dev gain (+2.09 over the base model, SE 0.85) is real. The recipe is run 8b's, with one change: the seed.

- **Seed.** SkyRL v0.3.0 has one seed, `trainer.seed`. It seeds the train data order (`build_dataloader`'s `torch.Generator`), the vLLM engines (`seed=cfg.trainer.seed`) and `random`/`numpy`/`torch` on the trainers. There is no random init: training starts from the pretrained weights, with no LoRA. **Run 8b used the default, 42; run 9 used 9**, so all three changed. The data split, `heldout_dbs.parquet` and BIRD dev scoring are unchanged (`score_bird_dev.sh` sets no seed, as for the base model and run 8b). The data SHA-256s match run 8b's (`f36f033c…`, `d288ab9b…`).
- **Command.** Run 8b's command with `trainer.seed=9` appended. The Mac dry run's composed command differs from run 8b's only in that line.

**The run went in three legs, by Rafey's decisions.** The stop rule set in advance would have ended it at round 20:

| Leg | UTC | What happened |
|---|---|---|
| 1 | 07:59:07–08:55:23 | Step-0 eval, steps 1–20. **dH20 = +0.39** (SE 1.71) < +2: the driver stopped training; BIRD dev not scored. The step-20 export was copied to the Mac (verified 09:43) |
| 2 | 09:18:04–09:46:43 | Rafey: resume to the round-30 look. Resumed from the step-20 checkpoint (`resume_mode=latest`, `trainer.eval_before_train=false`, seed 9). **dH30 = +1.96** (SE 1.67), 0.04 under the bar: stopped |
| 3 | 09:53:23–11:29:21 | Rafey: continue to 70 with no further check, then score BIRD dev. Resumed from the step-30 checkpoint; `scripts/train/heldout_db_driver.sh` was run as copies with the round-20 (leg 2) or both checks (leg 3) removed |
| Score | 11:29:37–11:39:06 | Step-70 export on BIRD dev |

Each resume reloaded the trainer, data-loader and policy state (`Resuming from global_step: 20` / `30`), so the data order continued where it stopped. The vLLM engines restarted with seed 9 at each resume, so sampling after steps 20 and 30 is not the single random stream an unbroken run would draw.

**Result: BIRD dev 60.3%, against run 8b's 60.6% and the base model's 58.5%.** The step-70 export answers 60.3% of BIRD dev right. Paired by question, that is **+1.83 points over the base model (SE 0.82)**, with 93 questions flipped wrong to right and 65 right to wrong. **Against run 8b it is −0.26 (SE 0.77)**: +68 −72, the same within noise. Averaging the two runs per question gives +1.96 over the base model (SE 0.74). 857 questions are right in both runs, and 997 in at least one.

| Split | Questions | Answer correct | SkyRL correct | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **60.3%** (58.5% / 60.6%) | **60.0%** (58.0% / 60.4%) | **99.1%** (97.8% / 99.2%) | 1.27 (1.24 / 1.26) | 5.8% (5.9% / 6.0%) |
| Simple | 925 | 68.3% (66.3% / 67.9%) | 67.9% | 99.4% | 1.17 | 4.3% |
| Moderate | 464 | 49.8% (49.6% / 50.6%) | 49.6% | 99.4% | 1.36 | 8.1% |
| Challenging | 145 | 42.8% (37.2% / 45.5%) | 42.8% | 96.6% | 1.56 | 6.6% |

In brackets: base model / run 8b. Scored with `scripts/train/score_bird_dev.sh` and the baseline's settings. The scoring manifest differs from run 8b's only in commit and model (its `model_sha256` for `model.safetensors` is `7f1de293…`, the same as the copy on the Mac). Flips against the base model: simple +51 −32, moderate +27 −26, challenging +15 −7. Against run 8b: simple +39 −35, moderate +22 −26, challenging +7 −11. Turns per question 2.27; 99.0% of questions run at least one query. Scores: 920 questions scored 1.0, 600 scored 0.0, 14 scored −1.0 (run 8b: 926 / 595 / 13). 10 transcripts contain a SQL timeout.

**Held-out databases H** (204 questions × 5 samples, gym v1), run 9 and run 8b:

| After step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H, run 9 | 54.1% | 53.3% | 54.5% | 56.1% | 57.2% | 58.7% | 59.2% | 58.9% |
| dH (SE), run 9 | | −0.78 (1.50) | **+0.39 (1.71)** | **+1.96 (1.67)** | +3.04 (1.53) | +4.61 (1.69) | +5.10 (1.64) | **+4.80 (1.64)** |
| dH, run 8b | | +2.55 | **+5.98** | **+4.51** | +4.41 | +5.69 | +5.59 | **+6.67** |

Step-0 check: H = 54.1% against the screen's 50.3% (+3.8, under the 5-point flag). Run 8b measured the same base model at 52.1% with seed 42, so the eval's sampling alone moves H by 2 points. Run 9's held-out gain came later than run 8b's: flat to step 20, then up to about +5 by steps 50–70, where run 8b already was at step 20.

**Practice exact rate T** (`repeat_report.py`) rose as in run 8b:

| Steps | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 | 51–60 | 61–70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean T | 45.5% | 47.1% | 53.1% | 49.2% | 52.8% | 53.2% | 57.6% |
| Tied groups | 30.3% | 32.7% | 38.8% | 44.1% | 43.0% | 47.2% | 46.6% |

**Step time** 115–123 s on average per leg (run 8b: about 137 s); each held-out eval took 204–216 s. `pod_setup.sh` took 9.5 min (run 8b: 5). Each resume took about 3.7 min from launch to the loaded checkpoint. The disk peaked at about 68% of 350 GB (the ckpt plus up to four exports, step 54 being the epoch end).

**Keeping the model.** Each export is one 17.6 GB fp32 `model.safetensors`. The copy-back speed is set by the Mac's downlink: about 6 MB/s, the same from the pod as from Hugging Face's CDN, and parallel streams do not help. zstd shrinks the file only 9%. So each copy took about 47 min, not the 10 planned. `fetch_model.sh` (in the run folder's `pod/`) copies 1 GiB byte ranges with retries and resume, hashes on the pod meanwhile, and checks every file's SHA-256 on the Mac. It was tested on the pod with a planted bad range and an interrupted copy.

| Model on the Mac | Copied (UTC) | `model.safetensors` SHA-256 | SHA-256 of the 6-file list |
|---|---|---|---|
| `~/data/models/qwen3-4b-heldout-db-run9-step70/` (BIRD dev 60.3%) | 11:26:07–12:14:52 (2,877 s) | `7f1de293ce4207218ead2f78b8ccf49ffcfc72900d0ffb35eec64cbc3639296b` | `07a54cc2eeec38261966a01f5fef077174456588762e6930fbed7524a43928ba` |
| `~/data/models/qwen3-4b-heldout-db-run9-step20/` | 08:56–09:43 (2,788 s) | `ddeeebc2fbd88b48c5ca886e15bf9165a3a4647f6e64132de0df1bf5e9372499` | `33160c1669ec1aa047bf46139123e14a6f7fe9c46adb256f2855e124aa406c82` |

The per-file lists sit beside each folder (`<name>.sha256`). The step-70 copy started as soon as SkyRL had written that export, so it overlapped the step-70 eval and the BIRD dev scoring; the pod then sat 36 min only for the copy (about $21).

**Cost.** This pod: $155.83 (266.2 min), including about 29 min held between legs while Rafey decided, with the step-20 copy running. The balance fell from $221.99 to $68.50. Self-delete deadline: 270 min after creation (12:19:00 UTC), moved to 13:19:00 UTC with Rafey's approval when the copy speed was measured; the pod was terminated 64 min before it.

**What it shows.** The BIRD dev gain repeated: +1.83 (SE 0.82) with a new seed, against run 8b's +2.09 (SE 0.85). The two runs agree (−0.26, SE 0.77) and together give +1.96 (SE 0.74) over the base model, about 2.6 SE. Run 9 lands 0.2 points under the 60.5% bar on its own. The stop rule set in advance (+2 at rounds 20 and 30) would have stopped this run at round 20 with no BIRD dev score. Here the held-out gain came between steps 30 and 50, so the round-20/30 looks are too early and too noisy (SE about 1.6) to judge a run by. Run 9 trained in three legs from checkpoints, not in one unbroken run.

## P2 eighth launch (option B): Qwen3-4B on BIRD plus Spider, checked on held-out databases: BIRD dev 60.6%

_Run 2026-12-15/16 on RunPod pod `ckmi3xzcxdteu6` (`dbscout-run8b`, 8× H100 SXM, secure cloud, US-GA-2, $35.12/h), 19:36:48–23:20:18 UTC (12:36–4:20 am PKT): 223.5 min, $130.82. Setup 19:37–19:43 (`pod_setup.sh` 5 min), training 19:43:46–23:09:32 (step-0 eval, 70 steps, 8 evals), BIRD dev scoring 23:09:49–23:18:56, then copy-back and terminate. Nine creates were refused for capacity between 19:25 and 19:36. Commit `1957651`, clean in both manifests. Run folder: `runs/qwen3-4b-heldout-db-run8b-20261216/` (gitignored); the model export and the batch dumps were not kept._

Run 4 trained on SkyRL-SQL-653's 359 questions (253 SynSQL, 106 Spider) and runs 5–7 on BIRD train only; none moved BIRD dev (58.0–58.6% against the base model's 58.5%). Run 7's held-back questions rose, but they came from training databases. This run tests one new lever, more databases: BIRD train's questions from 58 databases plus the Spider questions the screens kept, from 135 more. Its mid-run check holds out 10 whole BIRD train databases, so it asks the question BIRD dev asks ([plan](../runs/heldout-db-plan-20261215/plan.md), option B).

Run 7's recipe (gym v1, base `Qwen/Qwen3-4B@1cfa9a72`, conversation layout, batch 64, 5 samples, lr 1e-6, KL off, 6 turns, temperature 0.6, top-p 0.95, 3,000 tokens per turn, `logprobs=null`, exports every 10, held-back eval of 5 samples every 10 steps and before training), with three changes: the training file is `train_bird_spider.parquet` (3,505 questions: 2,283 BIRD + 1,222 Spider, [above](#p2-spider-full-screen-base-qwen3-4b-on-the-other-6157-spider-train-questions-5-samples-each)), the eval set is `heldout_dbs.parquet` (204 questions on 10 held-out BIRD databases), and 70 steps (54 per pass, 2 epochs):

```
GYM=dbscout TRAIN_SET=bird MAX_STEPS=70 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_bird_spider.parquet \
VAL_FILE=$DBSCOUT_DATA/bird_train/heldout_dbs.parquet scripts/train/qwen3_4b_small.sh
```

`scripts/train/heldout_db_driver.sh` ran beside it and applied the stop rule: dH = H − H at step 0, paired by question, must be +2 points or more at step 20 and at step 30, or training stops with no BIRD dev score.

**Result: BIRD dev 60.6%, just over the 60.5% bar.** The step-70 export answers 60.6% of BIRD dev right, against the base model's 58.5% and run 7's 58.6%. Paired by question that is +2.09 points (SE 0.85) over the base model, with 102 questions flipped wrong to right and 70 right to wrong. Run 7's same-database check rose as much and BIRD dev did not move; here both moved.

| Split | Questions | Answer correct | SkyRL correct | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **60.6%** (58.5% / 58.6%) | **60.4%** (58.0% / 57.6%) | **99.2%** (97.8% / 97.6%) | 1.26 (1.24 / 1.21) | 6.0% (5.9% / 6.3%) |
| Simple | 925 | 67.9% (66.3% / 67.1%) | 67.8% | 99.8% | 1.18 | 3.9% |
| Moderate | 464 | 50.6% (49.6% / 47.4%) | 50.4% | 99.1% | 1.34 | 7.7% |
| Challenging | 145 | 45.5% (37.2% / 40.0%) | 44.8% | 95.2% | 1.49 | 11.1% |

In brackets: base model ([conversation-layout baseline](#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)) / seventh launch. Scored with `scripts/train/score_bird_dev.sh` and the baseline's settings (5 turns); the manifest differs from the baseline's only in model, GPUs and commit. Flips against the base model: simple +51 −36, moderate +32 −27, challenging +19 −7. Against run 7: +92 −62 (+1.96 points, SE 0.81). Turns per question 2.26; 98.7% of questions run at least one query. Scores: 926 questions scored 1.0, 595 scored 0.0, 13 scored −1.0 (base: 890 / 611 / 33). 2 transcripts contain a SQL timeout.

**Held-out databases H** (204 questions × 5 samples, gym v1):

| After step | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H | 52.1% | 54.6% | 58.0% | 56.6% | 56.5% | 57.7% | 57.6% | 58.7% |
| dH (SE) | | +2.55 (1.38) | **+5.98 (1.41)** | **+4.51 (1.49)** | +4.41 (1.51) | +5.69 (1.46) | +5.59 (1.48) | **+6.67 (1.50)** |

Step-0 check: H = 52.1% against the screen's 50.3% on the same 204 questions (+1.8 points, under the 5-point flag). Both looks were up (dH20 = +5.98, dH30 = +4.51), so training went on to 70. dH70 = +6.67 was still up, so the driver scored the step-70 export rather than step 30's.

**Practice exact rate T** (the share of each step's 320 samples scoring 1.0; `repeat_report.py`) rose, unlike runs 6 and 7:

| Steps | 1–10 | 11–20 | 21–30 | 31–40 | 41–50 | 51–60 | 61–70 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean T | 44.1% | 46.1% | 49.7% | 52.1% | 49.4% | 52.6% | 54.3% |
| Tied groups | 33.4% | 34.4% | 39.4% | 40.2% | 43.0% | 48.1% | 47.0% |

Steps 55–70 are the second pass, so part of the late rise is questions seen before. Tied groups climbed from 33% to 47% as more groups went all-right.

**Step time** about 137 s (as run 7); each held-out eval took about 228 s (run 7: 139–174 s on 200 questions); 10 steps with their eval, checkpoint and export took about 27 min. The disk peaked at about 58% of 350 GB.

**Cost.** This pod: $130.82 (223.5 min). With the Spider screens (B1 $0.98, B2 $7.06), option B cost $138.86 of GPU. The self-delete deadline was first 239 min after creation (the $140 cap), then 00:07:17 UTC once Rafey approved 30 more minutes; the run finished 47 minutes before it. The balance fell from $153.05 to $24.58 over the run.

**What it shows, and what it doesn't.** One BIRD dev score, 1.6 SE (unpaired) or 2.5 SE (paired) above the base model, and 0.1 point over the bar set in advance. It is the first run whose held-out check and BIRD dev moved together, and the only change from run 7's recipe family is more databases (and more questions). It is one run with one seed; repeating it, or scoring the step-30 export too, would tell how much of the +2.1 is noise.

## P2 Spider full screen: base Qwen3-4B on the other 6,157 Spider train questions, 5 samples each

_Run 2026-12-15 on RunPod: four RTX 4090 pods (secure cloud, $0.89/h each, `dbscout-spider-b2-0` to `-3`, ids `20fhb1i1358oum`, `8yw5xbc8bcjor8`, `s292vh3d10d1hb`, `inxeblkj5tn1um`), 17:10–19:20 UTC, 475.8 pod-minutes, $7.06, each terminated once its run folder was copied back. Commit `055c914`, clean in every manifest. Run folder: `runs/spider-full-screen-20261215/` (gitignored). Kept questions: `~/data/spider/spider_rest6157_learnable.parquet` (1,142 rows, sha256 `e2ecf3ec…`)._

This is option B's full screen (B2), approved by Rafey on 2026-12-15 after the [pilot](#p2-spider-pilot-screen-base-qwen3-4b-on-400-spider-train-questions-5-samples-each). It screens every Spider train question the pilot did not: all of `~/data/spider/train_spider.parquet` except the 400 pilot questions. The 6,157 were dealt round-robin into 4 shards (`shard_questions.py`), one per pod. Each pod ran the pilot's exact settings; every manifest differs from the pilot's only in commit and question file. `merge_shards.py` joined the 30,785 episodes, `score_groups.py` rescored them with gym v1 on the Mac, and `select_learnable.py` kept the questions whose 5 rewards are not all equal. Spider is keyed on (data, index): its `extra_info.index` overlaps BIRD's.

| 5 samples under gym v1 | Questions | Share | Pilot | Both (6,557) | BIRD screen |
|---|---:|---:|---:|---:|---:|
| All 5 exact right (1.0) | 4,306 | 69.9% | 68.2% | 4,579 (69.8%) | 48.5% |
| All 5 score 0 | 216 | 3.5% | 4.2% | 233 (3.6%) | 16.8% |
| All 5 tied at one partial score | 493 | 8.0% | 7.5% | 523 (8.0%) | 4.7% |
| All 5 −1 | 0 | 0.0% | 0.0% | 0 | 0.0% |
| **1–4 exact right** | **947** | 15.4% | 18.0% | 1,019 | 21.9% |
| **0 exact right, differing partial credit** | **195** | 3.2% | 2.0% | 203 | 8.0% |
| **Kept** | **1,142** | **18.5%** | **20.0%** | **1,222 (18.6%)** | **29.9%** |

The kept share is inside the pilot's 95% interval (16.2–23.8%). Over all 30,785 attempts: answer correct 78.7% (pilot 79.0%), format OK 99.4%, 0.91 queries and 1.91 turns per attempt. Gym v1 outcomes: 24,217 exact, 4,653 near miss, 1,381 wrong rows, 326 no rows, 100 SQL error, 60 no answer, 48 bad format; mean reward +0.834. 5 attempts hit a SQL timeout.

The SkyRL replay differs from the recorded reward 0 times. There are 2 observation mismatches, both on one question (`spider-train-3662`, samples 0 and 3). Both ran the same single query and score the same on replay, so the likely cause is row order or padding differing between SQLite builds; the BIRD screen had 4–43 per shard. No gym, prompt or database problem.

**Time and cost.** Each shard (about 7,700 attempts) took 107–112 min with 32 in flight (0.8–1.0 s each), plus 4–11 min of setup. Pod 3's model download was throttled by Hugging Face. 475.8 pod-minutes at $0.89/h is $7.06; the balance fell $7.08. Secure RTX 4090s were scarce, and 8 creates were refused for capacity before all 4 pods came up. Each run log ends with an `EXIT` line, and the wait loop watched for that line, so no pod idled more than about 2 minutes after its eval.

**Option B's training file.** `scripts/train/merge_train_sets.py` merges `train_minus_heldout_dbs.parquet` (2,283 BIRD questions, 58 databases) with the 80 + 1,142 kept Spider questions (135 databases) into `~/data/bird_train/train_bird_spider.parquet`: 3,505 rows, sha256 `f36f033c…`. No row is on a held-out or BIRD dev database, and no (data, index) pair repeats. In 70 steps of 64 questions, each is seen about 1.28 times.

## P2 Spider pilot screen: base Qwen3-4B on 400 Spider train questions, 5 samples each

_Run 2026-12-15 on RunPod: one RTX 4090 pod (secure cloud, $0.89/h, `dbscout-spider-pilot`, id `vd8757641ydvnd`), 13:15–14:22 UTC, 66 min, $0.98, then terminated. Commit `a96a6d4`, clean in the manifest. Run folder: `runs/spider-pilot-screen-20261215/` (gitignored). Kept questions: `~/data/spider/spider_pilot400_learnable.parquet` (80 rows, sha256 `c18ecb5c…`)._

This is option B's pilot: should Spider train questions join BIRD train's for the held-out-database run? It checks for gym, prompt and database problems before paying for the full screen, and measures how many questions it would keep.

`scripts/train/sample_questions.py` drew 400 of the 6,557 questions in `~/data/spider/train_spider.parquet` (seed 20261215, sha256 `8dadb69c…`). The pod range-read Spider's 166 databases from the pinned `data.zip` with `scripts/train/fetch_spider.py` (9 s). It ran `dbscout eval --engine vllm --questions spider_pilot400.parquet --samples 5` with the BIRD screen's settings; the manifest differs from a BIRD screen shard's only in commit and question file. `score_groups.py` rescored every episode with gym v1 on the Mac (0 observation mismatches, 0 SkyRL replay differences), and `select_learnable.py` kept the questions whose 5 gym v1 rewards are not all equal. Spider was screened on its own: its `extra_info.index` overlaps BIRD's.

| 5 samples under gym v1 | Questions | Share | BIRD screen |
|---|---:|---:|---:|
| All 5 exact right (1.0) | 273 | 68.2% | 48.5% |
| All 5 score 0 | 17 | 4.2% | 16.8% |
| All 5 tied at one partial score | 30 | 7.5% | 4.7% |
| All 5 −1 | 0 | 0.0% | 0.0% |
| **1–4 exact right** | **72** | 18.0% | 21.9% |
| **0 exact right, differing partial credit** | **8** | 2.0% | 8.0% |
| **Kept** | **80** | **20.0%** | **29.9%** |

Over all 2,000 attempts: answer correct 79.0% (BIRD train 60.6%), format OK 99.5%, 0.89 queries and 1.89 turns per attempt. Gym v1 outcomes: 1,580 exact, 288 near miss, 100 wrong rows, 17 no rows, 10 SQL error, 5 bad format; mean reward +0.835. No tool call timed out. Several of the 30 partial-credit ties are Spider gold quirks: one gold SQL filters `width > 5` for "length above 5", and another selects the columns in the other order.

Projected to all 6,557 questions, 20.0% kept (95% interval 16.2–23.8%, with finite-population correction) is about 1,311 questions (1,062–1,560).

**Time and cost.** 2,000 attempts took 29.9 min with 32 in flight (0.9 s each), and setup took 3.7 min. That works out to $0.0011 a question, half the BIRD screen's rate, so the other 6,157 questions would cost about $7–8. The pod then sat idle for 31 of its 66 minutes ($0.46) because the wait loop's process check matched its own command.

## P2 cheap checks: raising BIRD dev without training (majority vote, greedy, a prompt line, smarter picking)

_Run 2026-12-15. Checks 1 and 5 on the Mac. Checks 2–3 on RunPod pod `rd9n0pygw94rqd` (RTX 4090, secure, US-TX-3, $0.89/h), 11:31–13:49 UTC, about $2.05. Check 4 on 4 RTX 4090 pods (`dbscout-vote-s1..s4`), 13:49–15:00 UTC, about $4.03. Evals ran commit `324b2d6`, clean in every manifest. Run folder: `runs/cheap-checks-20261215/` (gitignored), with the full write-up in its `report.md`._

Four RL runs left BIRD dev flat (58.4 / 58.0 / 58.2 / 58.6 against 58.5), so these checks look for a gain without training. Base `Qwen/Qwen3-4B@1cfa9a72` throughout. Pass mark: +2 points over 58.5 (one SE is about 1.3 points).

| Check | Score | Change | SE | Passed? |
|---|---:|---:|---:|---|
| Baseline (BIRD dev, 1 try) | 58.5 | | | |
| 1. Majority vote, BIRD **train** (8,318 q): single try → vote → best of 5 | 60.8 → **63.4** → 70.4 | +2.6 vs single try | 0.17 | yes, on train only |
| 2. Greedy decoding (T 0) | 58.0 | −0.5 | 0.85 | no |
| 3. Prompt line: run the final SQL first | 58.3 | −0.1 | 0.86 | no |
| 4. Majority vote, BIRD dev (5 answers): single try → vote → best of 5 | 58.1 → **60.6** → 67.5 | **+2.15** | 0.62 | **yes** (bar 60.5, cleared by 0.1) |
| 5. Smarter picking among the same 5 answers (frozen on train) | 60.6 → **61.2** | +0.52 vs the vote | 0.24 | no (bar +1 point and 2 SE) |

Changes for checks 2–4 are paired with the baseline run over the same 1,534 BIRD dev questions.

**1. Majority vote on the question screen.** Each of the screen's 41,590 tries (5 per question, 6 turns, T 0.6) was re-run read-only on the Mac with SkyRL's grader (rows as a set, 30 s): 99.83% agree with what the pod recorded. Tries vote with the rows they return; errored answers and tries with no answer don't vote, but an empty result does; on a tie the earliest try's group wins (`dbscout.eval.vote`, `scripts/eval/majority_vote.py`). Biggest group 5/5: 5,162 questions, 4/5: 1,356, 3/5: 1,068, fewer: 732; 314 ties.

**2–3. Greedy and the prompt line.** Both used `dbscout eval --engine vllm` with the baseline's harness (conversation layout, 5 turns, 3,000 tokens per turn, 32 in flight each), at the same time on one vLLM server. New options: `--temperature` and `--prompt-variant check-final-sql`. The variant adds one line after the system prompt's final-answer line: "Before you give the final <solution>, run your final SQL once in a <sql> block and check that its result makes sense." Its sha256 is `d9d555d8…`; the default prompt keeps `ccf3eb3a…`.

| | Baseline | Greedy | Prompt line |
|---|---:|---:|---:|
| Answer correct / right with good format / format OK | 58.5 / 58.0 / 97.8 | 58.0 / 57.6 / 97.0 | 58.3 / 58.0 / 97.9 |
| Flips wrong→right / right→wrong | | +81 / −89 | +85 / −87 |
| Turn-limit hits (5 turns, no answer) | 18 | 37 | 22 |
| Turns cut at 3,000 tokens | ~146* | 196 | 123 |
| Final SQL first run in an earlier `<sql>` | 77.9% | 83.6% | 82.4% |

\* Re-counted from the transcripts by tokenizing each turn; the baseline didn't record it. Runs now record `length_limited_turns` per episode. Greedy loops more (twice the turn-limit hits). The prompt line makes the model check its final SQL a little more often, but accuracy doesn't move.

**4. Majority vote on BIRD dev.** Default prompt, because check 3 gained less than +2. The baseline run is answer 1, since its manifest matches the new runs except the commit and two fields with default values. Four new full runs, one per pod, give answers 2–5, all with the baseline's settings. The rule is the same as check 1. Vote 60.6% against 58.5%: +2.15 (SE 0.62), with 62 questions flipping to right and 29 to wrong. Biggest group 5/5: 929 questions, 4/5: 261, 3/5: 211, fewer: 133; 72 ties. The four new runs alone score 57.6–58.4%. vLLM refused a request with HTTP 400 three times (s1 twice, s4 once), most likely a prompt past the 40,960-token context. Those runs were resumed in place, which redrew the up-to-32 questions in flight each time.

**5. Smarter picking among the same 5 answers (Mac, free).** Rules were chosen on BIRD train only, with a hold-out by database, and frozen in `docs/picking-frozen.md` before BIRD dev was scored once (`dbscout.eval.pick`, `scripts/eval/pick_features.py`, `scripts/eval/pick_rules.py`). On train, 23 rules were tried. Only "an empty result doesn't vote" clearly helps: +0.61 (SE 0.09), 51 questions gained and none lost. Loose grouping does almost nothing. Tie-breaks add about +0.1. Down-weighting answers whose final SQL was never run hurts.

| Frozen rule | Train change vs vote (SE) | Held-out databases | BIRD dev | BIRD dev change vs vote (SE) | Flips +/− |
|---|---:|---:|---:|---:|---|
| Plain vote | | | 60.63 | | |
| Main: empty or lone NULL doesn't vote, loose groups, tie-breaks (final SQL run first, no limit hit, fewer turns, fewer columns) | +0.89 (0.13) | +0.92 (0.22) | **61.15** | +0.52 (0.24) | +11 / −3 |
| Backup: empty doesn't vote | +0.61 (0.09) | +0.60 (0.15) | 60.95 | +0.33 (0.15) | +5 / −0 |

Not a real gain: both clear 2 SE but neither reaches +1 point, as the freeze file predicted from train. The gap to best of 5 is mostly a wrong answer with a clear majority. Picking without the correct answer can't reach it.

**Built in (approved 2026-12-15).** `dbscout eval --attempts 5` answers each question 5 times with the same harness and prompt, re-runs each final SQL on the question's database, and keeps the attempt the backup rule picks (`VotingRunner` in `dbscout.eval.runner`). The default stays `--attempts 1`, one try, so baselines are unchanged. The vote sees only the rows; a test fails if it reads the correct SQL or an attempt's grade. Replaying check 4's 5 answers through it (`scripts/eval/replay_vote.py`, `runs/cheap-checks-20261215/builtin-vote-replay/`) gives 60.95% for the backup rule and 60.63% for the plain vote, the same as above, with the plain vote picking the same attempt as check 4 on all 1,534 questions. Cost: 5 times the generation. Check 4's runs took 54–62 min each on one RTX 4090 with 32 in flight, so a voted BIRD dev run is about 5 h on one 4090 at the same 32 in flight (about $4.50 at $0.89/h). An attempt's time per question was 65–76 s on average in those runs; a question's 5 attempts run one after another, so a voted answer takes about 5–6 min.

## P2 seventh launch: Qwen3-4B repeating 650 learnable BIRD questions, stopped at step 30

_Run 2026-12-15 on RunPod pod `nuoi7ek9qaiejb` (8× H100 SXM, secure cloud, EUR-IS-3, $35.12/h), 07:25:52–09:15 UTC: 109 min; the balance fell $61.55. Self-delete timer at 11:55:52 (4.5 h from pod start). Setup 07:28–07:34 (`pod_setup.sh` 5 min), training 07:34–08:58 (84 min), BIRD dev scoring 9 min, then a 6-minute hold while Rafey decided whether to resume from the step-30 checkpoint (Rafey said stop). Commit `c24d2a0`, clean in both manifests. Run folder: `runs/qwen3-4b-repeat-run7-20261215/` (gitignored); the model export and the batch dumps were not kept._

Runs 4–6 changed the data three times and BIRD dev never moved. Our settings match MTIR-SQL and SkyRL-SQL except training length: every run showed each question at most once, while SkyRL-SQL showed each of its 653 questions 24–30 times. This run tests repetition: 650 questions, about 8 passes in 80 steps, with 200 other questions held back to tell learning from memorizing.

**Split** (`scripts/train/split_repeat.py`, seed `20261215`): two disjoint random sets of `train_learnable.parquet`'s 2,487 rows, same 13 columns. `train_repeat650.parquet` (650 rows, sha256 `3883954e…`, 67 databases) and `heldout200.parquet` (200 rows, sha256 `6a4f998b…`, 59 databases). The held-back questions are new questions, not new databases. Base model's exact rate in the screen (all 5 tries, same sampling): **41.9%** on the 650, **38.9%** on the 200.

Run 6's recipe (gym v1, base `Qwen/Qwen3-4B@1cfa9a72`, conversation layout, batch 64, 5 samples, lr 1e-6, KL off, 6 turns, temperature 0.6, top-p 0.95, 3,000 tokens per turn, `logprobs=null`, batch dumps on, exports every 10), with three changes: the training file is the 650 (650 // 64 = 10 steps per epoch, 8 epochs for 80 steps); the in-training eval is the 200 held-back questions instead of Spider dev, 5 samples each, every 10 steps and before training, scored by gym v1; and evals now sample at temperature 0.6, top-p 0.95, `logprobs=null` (run 6's Spider evals ran at SkyRL's eval default, temperature 1.0, top-p 1.0):

```
GYM=dbscout TRAIN_SET=bird MAX_STEPS=80 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_repeat650.parquet \
VAL_FILE=$DBSCOUT_DATA/bird_train/heldout200.parquet scripts/train/qwen3_4b_small.sh
```

**Result: practice rate flat, stopped at step 30.** dT = +1.34 points (SE 2.23), short of the +2 needed, so the rule stopped training. The held-back rate rose more: dH = +4.50 points (SE 1.77, paired by question). The step-30 export answers 58.6% of BIRD dev right, against the base model's 58.5% and run 6's 58.2%, short of the ~61% bar.

| Split | Questions | Answer correct | SkyRL correct | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **58.6%** (58.5% / 58.2%) | **57.6%** (58.0% / 57.5%) | **97.6%** (97.8% / 97.7%) | 1.21 (1.24 / 1.32) | 6.3% (5.9% / 6.5%) |
| Simple | 925 | 67.1% (66.3% / 65.8%) | 66.0% (65.6% / 65.1%) | 97.8% | 1.15 | 3.9% |
| Moderate | 464 | 47.4% (49.6% / 48.3%) | 46.8% (49.4% / 47.6%) | 97.4% | 1.27 | 9.2% |
| Challenging | 145 | 40.0% (37.2% / 41.4%) | 39.3% (37.2% / 40.7%) | 96.6% | 1.40 | 10.3% |

In brackets: base model / sixth launch. Scored with `scripts/train/score_bird_dev.sh` and the baseline's settings (5 turns). Flips against the base model: +80 −78 (simple +43 −35, moderate +22 −32, challenging +15 −11); against run 6: +88 −82.

**Held-back exact rate H** (200 questions × 5 samples, gym v1):

| After step | 0 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|
| H | 41.8% | 44.5% | 44.3% | 46.3% |

Step-0 check: H = 41.8% against the screen's 38.9% on the same 200 questions (+2.9 points, under the 5-point flag).

**Practice exact rate T and tied groups per step** (`scripts/train/repeat_report.py`, from the rewards saved beside each batch dump; T is the share of the 320 samples scoring 1.0):

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T | 46.9% | 39.7% | 52.2% | 40.3% | 43.8% | 43.4% | 41.9% | 41.6% | 48.8% | 43.4% |
| Tied | 29.7% | 34.4% | 45.3% | 18.8% | 34.4% | 31.2% | 34.4% | 34.4% | 34.4% | 31.2% |
| **Step** | **11** | **12** | **13** | **14** | **15** | **16** | **17** | **18** | **19** | **20** |
| T | 50.6% | 41.6% | 47.2% | 37.5% | 47.5% | 44.7% | 53.8% | 49.1% | 39.1% | 41.2% |
| Tied | 37.5% | 26.6% | 34.4% | 25.0% | 43.8% | 42.2% | 35.9% | 35.9% | 26.6% | 46.9% |
| **Step** | **21** | **22** | **23** | **24** | **25** | **26** | **27** | **28** | **29** | **30** |
| T | 47.2% | 49.7% | 41.2% | 49.4% | 47.8% | 46.6% | 38.1% | 33.8% | 50.3% | 51.2% |
| Tied | 39.1% | 45.3% | 32.8% | 42.2% | 40.6% | 35.9% | 42.2% | 28.1% | 31.2% | 35.9% |

Mean T: 44.2% over steps 1–10, 45.2% over 11–20, 45.5% over 21–30 (per-step SD over 1–10: 3.96 points). Tied groups 35.2% on average, rising from 32.8% to 37.3%. 1,703 of 9,600 samples got partial credit and 285 scored −1. By step 30 each question had been seen about 3 times.

**Round-30 rule** (`dbscout.gym.repeat_rule`): dT = mean T over steps 21–30 minus steps 1–10; dH = H at step 30 minus step 0; "up" is +2 points or more. dT not up, so stop, whatever dH says. dH's standard error is paired by question (each question's exact share at step 30 minus step 0). dH is the larger move, but 200 questions give an SE of about 1.8 points, so +4.5 is 2.5 SE: suggestive, not settled. It did not show on BIRD dev (+0.1 point).

**After step 1** the batch dump showed gym v1's rewards (`check_dump_rewards.py`): 68 of 320 rewards were partial (0.0002 to 0.5), 11 were −1, 3 of those with exactly one closed `<solution>`.

**Step time** 136.7 s on average (median 131.8 s, 104–225 s). Each held-back eval (1,000 trajectories) took 139–174 s; a checkpoint 54–60 s and an export 30–34 s. At step 5 the projection put step 80 plus BIRD dev scoring and copy-back at about 11:18 UTC; at step 11 about 11:27; both inside the 4 h 15 min target (11:40:52).

**Decision: dbscout training stops here, at the base model's 58.5%.** Three data changes (runs 4–6) and repetition (this run) all left BIRD dev within noise of the base model.

## P2 sixth launch: Qwen3-4B after 30 GRPO steps with gym v1 on the learnable BIRD questions

_Run 2026-12-15 on RunPod pod `6vjxahajonm8r9` (8× H100 SXM, secure cloud, AP-IN-2, $35.12/h), 00:15:24–02:05 UTC: 110 min; the balance fell $61.82. Setup 00:18–00:26 (`pod_setup.sh` 7 min, then a fix to its last check; below). The first training attempt crashed in the step-0 eval and was relaunched at 00:34 (below), training ran 00:34–01:55 (80 min), BIRD dev scoring 9 min. Commit `1445619`, clean in both manifests. Run folder: `runs/qwen3-4b-learnable-run6-20261215/` (gitignored); the model export and the batch dumps were not kept._

Launch 5's recipe (base `Qwen/Qwen3-4B@1cfa9a72`, conversation layout, batch 64, 5 samples per prompt, `logprobs=null`, batch dumps on, Spider-dev eval before training), with two changes: the reward is gym v1's (`GYM=dbscout`, [docs/gym-v1.md](gym-v1.md)), and the training file is the 2,487 questions the [question screen](#p2-question-screen-base-qwen3-4b-on-all-of-bird-train-5-samples-each) kept. Planned: up to 80 steps, exports and Spider-dev evals every 10, with a stop check at step 30:

```
GYM=dbscout TRAIN_SET=bird MAX_STEPS=80 EVAL_INTERVAL=10 KEEP_EXPORTS=30 \
BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_learnable.parquet scripts/train/qwen3_4b_small.sh
```

**Result: no gain, stopped at step 30.** The practice exact-answer rate did not rise (D = −1.16 points), so the stop rule ended training at step 30. The step-30 export answers 58.2% of BIRD dev right against the base model's 58.5% and launch 5's 58.0%, short of the ~61% bar. On the same questions, 86 flipped from wrong to right and 90 from right to wrong (against launch 5: 76 and 73).

| Split | Questions | Answer correct | SkyRL correct | SkyRL mean score | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **58.2%** (58.5% / 58.0%) | **57.5%** (58.0% / 57.6%) | +0.552 (+0.559 / +0.560) | **97.7%** (97.8% / 98.4%) | 1.32 (1.24 / 1.12) | 6.5% (5.9% / 6.7%) |
| Simple | 925 | 65.8% (66.3% / 65.9%) | 65.1% (65.6% / 65.5%) | +0.631 | 98.1% (98.3% / 98.8%) | 1.23 | 4.0% |
| Moderate | 464 | 48.3% (49.6% / 47.4%) | 47.6% (49.4% / 47.2%) | +0.446 | 97.0% (97.8% / 98.3%) | 1.44 | 9.6% |
| Challenging | 145 | 41.4% (37.2% / 41.4%) | 40.7% (37.2% / 40.0%) | +0.386 | 97.9% (95.2% / 96.6%) | 1.55 | 10.7% |

In brackets: base model ([conversation-layout baseline](#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)) / fifth launch. Scored with `scripts/train/score_bird_dev.sh` and the baseline's settings (5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn); the manifest differs from the baseline's only in model, GPUs and commit. Flips against the base model by difficulty: simple +41 −45, moderate +30 −36, challenging +15 −9. Turns per question: 2.32 (2.24 / 2.12). 98.2% of questions run at least one query (89.4% / 88.3%): the one behavior that changed. Scores: 882 questions scored 1.0, 617 scored 0.0 and 35 scored −1.0; 15 never give a `<solution>` (18 / 10). 8 transcripts contain a SQL timeout (4 / 5).

**Screening removed most tied groups, but the exact-answer rate stayed flat.** Per step, from the rewards the trainer saved beside each batch dump (`scripts/train/step_report.py`): the share of the 320 samples scoring 1.0, and the share of the 64 groups whose 5 rewards are all equal. Tied groups averaged 33.0% (22–41% per step) against launch 5's 74.8%, so each step learned from about 43 prompts instead of 16. 20% of samples got partial credit (1,915 of 9,600) and 3.8% scored −1 (368).

| Step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact | 47.5% | 46.6% | 47.8% | 50.6% | 47.2% | 46.3% | 42.2% | 43.8% | 42.5% | 40.0% |
| Tied groups | 37.5% | 29.7% | 32.8% | 37.5% | 32.8% | 39.1% | 25.0% | 28.1% | 34.4% | 37.5% |
| **Step** | **11** | **12** | **13** | **14** | **15** | **16** | **17** | **18** | **19** | **20** |
| Exact | 45.0% | 39.7% | 48.4% | 40.9% | 43.4% | 48.8% | 40.3% | 47.5% | 44.1% | 45.9% |
| Tied groups | 25.0% | 35.9% | 35.9% | 37.5% | 26.6% | 28.1% | 40.6% | 21.9% | 26.6% | 32.8% |
| **Step** | **21** | **22** | **23** | **24** | **25** | **26** | **27** | **28** | **29** | **30** |
| Exact | 43.1% | 50.6% | 45.0% | 44.4% | 45.3% | 42.2% | 51.2% | 35.9% | 41.3% | 43.8% |
| Tied groups | 37.5% | 37.5% | 32.8% | 39.1% | 32.8% | 32.8% | 34.4% | 34.4% | 29.7% | 32.8% |

Mean exact rate: 45.4% over steps 1–10, 44.4% over 11–20, 44.3% over 21–30. The screen measured 41.0% exact on these questions with the base model (6 turns, same sampling), a little below the first steps of training (45.4%).

**Stop rule** (`dbscout.gym.stop_rule`): D = mean exact rate of steps 21–30 minus steps 1–10 = −1.16 points. Measured noise: the per-step rate's standard deviation over steps 1–10 is 3.22 points, and D's standard error is 1.73 points. D ≤ 0, so training stopped at step 30, after the step-30 export and Spider-dev eval. The step-5 projection had put step 80 plus scoring past the 3 h 45 min limit (about 04:10 against 04:00), so the plan was to stop at step 70 at the latest.

**Spider dev (the in-training eval, 1,034 questions) stayed flat, under gym v1's scores.** These numbers are not comparable with launch 5's, which used skyrl-gym's.

| After step | 0 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|
| Share scoring 1.0 | 74.0% | 73.9% | 73.6% | 74.9% |
| Mean score | +0.790 | +0.785 | +0.787 | +0.795 |
| Ran a query | 775 (75.0%) | 877 (84.8%) | 958 (92.6%) | 951 (92.0%) |

**Step time** was 137 s on average (median 136 s; 134 s on the steps without a save), against launch 5's 113 s without an eval. Generation took most of the extra time (49–118 s per step, 72 s on average), as the model ran more queries. Each Spider-dev eval took 110–119 s; a checkpoint and export 31 s.

**Two fixes before step 1.** Gym v1 had never run on a training pod. (1) `pod_setup.sh`'s BIRD train check pinned the SHA-256 of `train_filtered.parquet` and refused the new file; it now accepts both known files (`b86b1da`). (2) The step-0 eval crashed: after each rollout skyrl-gym calls `aggregate_metrics` on the registered entry point, and a `functools.partial` has none. Gym v1 is now registered through `EnvEntryPoint`, which has it, with a test (`1445619`). The crashed attempt's logs are in the run folder's `attempt1/`. After step 1 the batch dump was checked (`scripts/train/check_dump_rewards.py`): 63 of 320 rewards were partial (0.027 to 0.5) and none of the 11 −1 rewards came from a missing `<think>`. 10 had no `<solution>`; 1 wrote a literal `<solution>` inside its thinking, which gym v1 counts as a second tag.

## P2 question screen: base Qwen3-4B on all of BIRD train, 5 samples each

_Run 2026-12-14/15 on RunPod: 7 RTX 4090 pods (secure cloud, $0.89/h each, names `dbscout-screen-*`), 20:11–00:07 UTC; the balance fell $20.23. An eighth pod was terminated before setup because it downloaded at 194 bytes/s. Commit `b60e59a`, clean in every manifest. Run folder: `runs/bird-train-screen-20261215/` (gitignored). Output: `~/data/bird_train/train_learnable.parquet` (2,487 rows, the 13 columns of `train_filtered.parquet`, sha256 `edc5771b…`)._

Launch 5 learned nothing from about three quarters of its GRPO groups because all 5 samples of a prompt got the same score. This screen runs the base model on every training question first, so that training sees only the questions whose 5 samples score differently under gym v1.

The pool is the 8,318 questions of `train_filtered.parquet` that fit SkyRL's 6,000-token prompt limit. `scripts/train/shard_questions.py` split it round-robin into 24 shards of 346–347 questions. Each pod ran `scripts/train/screen_pod.sh`, which took shards from a queue and ran `dbscout eval --engine vllm --questions shard-k.parquet --samples 5` with the GPU check's settings (conversation layout, 6 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn, 32 in flight). A shard's manifest differs from the GPU check's only in commit, question file and its hash. `scripts/train/merge_shards.py` checked that the 24 manifests agree and that every question has exactly 5 episodes (41,590 in all); `scripts/train/score_groups.py` rescored every episode with gym v1 on the Mac, and `scripts/train/select_learnable.py` kept the questions whose 5 gym v1 rewards are not all equal. Rerun on the GPU check's 1,000 episodes, the pipeline reproduces that check's counts exactly (106 / 31 / 18 / 45).

| 5 samples under gym v1 | Questions | Share |
|---|---:|---:|
| All 5 exact right (1.0) | 4,035 | 48.5% |
| All 5 score 0 | 1,401 | 16.8% |
| All 5 tied at one partial score | 394 | 4.7% |
| All 5 −1 (no or broken `<solution>`) | 1 | 0.0% |
| **1–4 exact right** | **1,824** | 21.9% |
| **0 exact right, differing partial credit** | **663** | 8.0% |
| **Kept** | **2,487** | **29.9%** |

The 200-question GPU check predicted 22.5% kept; the full pool gives 29.9%. Under skyrl-gym's scores the same samples tie more often: 3,879 questions all right, 2,097 all wrong and only 2,341 mixed (28.1%). Gym v1 untied 373 of the 2,097 skyrl-gym all-wrong questions through partial credit.

Over all 41,590 attempts: answer correct 60.6%, skyrl-gym 1.0 60.1%, format OK 97.6%, 1.32 queries and 2.32 turns per attempt. Gym v1 outcomes: 25,276 exact, 4,583 near miss, 9,012 wrong rows, 991 no rows, 995 SQL error, 610 no answer, 112 bad format, 11 where the correct SQL itself fails; mean reward +0.616.

**Time and cost.** About 1.4–2.0 s per attempt per pod with 32 in flight; a shard of 1,735 attempts took 47–61 min. Setup took 6–7 min per pod from the start of `screen_pod.sh` to the first shard (dependencies, BIRD train's databases from `data.zip`, the model, vLLM start). Four pods screened 3 shards and three pods 4; the last pod finished at 00:06 UTC. The projection after the first shard's first 15 minutes was $20–21; the bill was $20.23.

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
