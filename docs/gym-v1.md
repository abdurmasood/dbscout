# dbscout gym v1: a reward environment to replace skyrl-gym's text2sql

_Approved by Rafey on 2026-12-14. Code: `src/dbscout/gym/`. Built and checked on the Mac only; no GPU was used._

## Why

Two 30-step GRPO runs (launches 4 and 5, [results.md](results.md)) left BIRD dev flat at about 58%. In launch 5, 66–88% of the 64 GRPO groups per step had all 5 samples tied, so each step learned from 8–22 questions. skyrl-gym's reward is only +1 / 0 / −1: a near miss scores the same as nonsense, and a tie gives GRPO nothing. Published multi-turn text-to-SQL RL that raised BIRD dev (MTIR-SQL on Qwen3-4B, arXiv 2510.25510; SQL-Trail, arXiv 2601.17699) used more than a right/wrong reward and filtered their questions. And in an earlier run, skyrl-gym gave −1 when the turn after an observation didn't open with `<think>`, and RL taught the model to stop querying.

## What stays from skyrl-gym 0.4.0

`DbscoutSqlEnv` extends skyrl-gym's own `SQLEnv` and changes only `step`'s reward. So everything the model sees is skyrl-gym's code:

```
 model turn ──► <solution>…</solution>? ──yes──► score the answer, episode ends
      │                │no
      │         turns == max_turns? ──yes──► score (no <solution> ⇒ −1), episode ends
      │                │no
      │         first <sql>…</sql> ──► skyrl-gym's tool, read-only, 5 s limit
      │                                  rows → frozenset → pandas table,
      │                                  cut to 50 rows if over 9,000 chars,
      │                                  + "<reminder>You have N turns left…"
      └────────────────◄── observation (a new user message) ◄──┘
```

- The real database file: `<db_path>/{SynSQL-2.5M/databases | spider/database | bird/train/train_databases}/<db_id>/<db_id>.sqlite`.
- Turn limit from the generator (`generator.max_turns=6` in `qwen3_4b_small.sh`); 5 s per exploration query; 30 s per grading query (answer and correct SQL each), with skyrl-gym's own executors.
- A turn with neither `<sql>` nor `<solution>` gets skyrl-gym's hint ("Your previous action is invalid…") and uses up a turn.
- **Running out of turns without a `<solution>`:** skyrl-gym ends the episode when `turns >= max_turns` and scores the whole transcript; with no `<solution>` its format check fails, so it scores **−1**. The last turn's `<sql>` is never run. The gym keeps both.
- Every connection is read-only (`dbscout.env.episode` patches skyrl-gym's `sqlite3`, as `dbscout eval` already does).

## Score table

| Final answer | Score | skyrl-gym gave |
|---|---:|---:|
| Exact match: same distinct rows as the correct SQL, row order ignored (skyrl-gym's frozenset compare) | **1.0** | 1.0 |
| Near miss: shares rows with the correct result after aligning columns (formula below) | **0 to 0.5** | 0 |
| Valid SQL, rows, none right | **0** | 0 |
| Valid SQL, no rows | **0** | 0 |
| SQL error, or over 30 s | **0** | 0 |
| Correct SQL fails (nothing to compare with) | **0** | 0 |
| No `<solution>` before the turns run out | **−1** | −1 |
| Broken `<solution>`: two of them, unclosed, empty, a `<think>`/`<sql>`/`<observation>` tag inside, or no `<think>…</think>` anywhere | **−1** | −1 |
| No `<think>` right after an observation | not checked | **−1** |
| Each exploration query | **0** (free) | 0 |

As in skyrl-gym, an empty answer to a question whose correct result is empty is exact. The training sets already drop those questions (SkyRL issue #2451). The format rules read only the model's own turns. skyrl-gym also counted tags inside SQL results.

## The near-miss formula

```
near miss = 0.5 × F1 × matched columns / max(answer columns, correct columns)

F1 = 2PR / (P + R) over distinct rows, both results cut to the matched columns
     P = shared rows / answer rows,   R = shared rows / correct rows
```

1. **Align columns** (`scoring.align_columns`). For every (correct column, answer column) pair, take the Jaccard overlap of their distinct non-NULL values. Match greedily, highest overlap first, each column at most once; ties go to the closest positions, then the leftmost. A pair with no shared value is never matched.
2. **Cut both results** to the matched columns, in correct-column order, and take distinct rows.
3. **Row F1** between the two. Both missing and extra rows cost, symmetrically.
4. **Column share**: matched columns ÷ the wider result's column count. Extra columns and missing columns both cost.
5. **× 0.5**, so the best near miss is half an exact match. It reaches 0.5 only when the answer is the correct result with its columns reordered.

Why this and not something simpler, from the base model's 619 wrong BIRD dev answers that have a `<solution>`:

| Choice | Why |
|---|---|
| **Rows, not loose values** | Value-level overlap (every cell in one bag) credits right values in wrong pairs: correct `{(Ann, 30), (Bob, 40)}`, answer `{(Ann, 40), (Bob, 30)}` would score the maximum. Row F1 scores it 0. |
| **Align columns first** | Plain row-tuple compare scores 0 whenever a column is extra or reordered. Those are common near misses: 50 of the 92 wrong answers with extra columns contain the exact correct result in some of their columns, and 12 more differ only in column order. The system prompt forbids extra columns, so they cost: one extra column halves the score (0.25). |
| **F1, not recall** | Recall alone rewards dumping a table. A 3-column, 1,000-row dump scores below 0.001 when 2 rows are right (test `test_dumping_a_whole_table_scores_almost_nothing`). |
| **Distinct rows** | Matches skyrl-gym's frozenset, so exact match means the same thing in both, and duplicates never pad F1. |
| **1 vs 1.0** | Python's `==`, as skyrl-gym: `1 == 1.0` (a REAL column's `3.0` matches an INTEGER `3`), `'1' != 1`. Float noise (`33.333333333333336` vs `33.33333333333333`) is not forgiven: 2 of the 551 valid wrong answers. Being stricter than the exact-match metric would make the reward and BIRD's EX disagree. |
| **NULLs** | Rows compare with `None == None`, as skyrl-gym. NULLs never align columns, so an all-NULL column can't pair with anything. |
| **Very large results** | One pass over the rows per column, then set operations: linear in rows. No enumeration of column permutations. The 30 s limit already caps what is fetched, as in skyrl-gym. |
| **No credit for close numbers** | 25 against 26 scores 0. Numeric closeness would pay for guessing, and the correct value doesn't say what scale counts as close. |
| **0.5 ceiling** | A near miss is never worth more than half a right answer, so getting it exactly right always pays. |

Known weaknesses, all visible in the free check below:
- **Coincidences between small integers:** correct `{3, 5}` against an answer `{1, 3}` from the wrong table scores 0.25 (bird-dev-861).
- **Extra-column answers with many rows can score 0.25:** the cut to the matched column collapses the extra column's rows. bird-dev-851 returns `(circuit, position)` in 216 rows and its positions are the correct 18.
- **Single-value answers get no partial credit:** 78% of the zero-scored wrong answers have a correct result of one value (a count, a max). Near misses help with lists and tables, not with aggregates.

## Exploring is free; the optional waste penalty

There is no bonus and no penalty per query, and a missing `<think>` after an observation no longer fails the answer. `waste.py` counts two kinds of waste, used for metrics and for an optional penalty:

- a query that repeats an earlier query of the episode (same text, ignoring whitespace);
- a query stopped at the 5 s limit.

The first run of a query that finishes is never waste. The penalty is **off by default** (`dbscout.waste_penalty=0.0`). When on, it is at most 0.05 per wasted query, capped at 0.25 per episode, and it only lowers scores above 0, never below 0. So a wasted query can't make an answer score worse than a wrong answer that never queried (0), −1 is never touched, and an exact answer (≥ 0.75) always beats the best near miss (0.5).

## Question filter

`question_filter.py` (with `scripts/train/filter_by_pass_rate.py`) drops the questions the base model gets right in 5 of 5 samples or in 0 of 5. Its input is a JSON Lines file of pass rates keyed by the row's `extra_info.index`, unique in SkyRL's and dbscout's training files:

```
{"index": 17, "passes": 3, "samples": 5}
```

`--only-measured` keeps only the rows with a pass rate, for when the rates were measured on a sample. With partial credit, a 0-of-5 question can still give a signal when its wrong answers score differently. The GPU check below measures how often that happens before we decide to drop them.

## How it plugs in

One setting: `GYM=dbscout` (default `skyrl`) in `scripts/train/qwen3_4b_small.sh`:

```
GYM=dbscout TRAIN_SET=bird scripts/train/qwen3_4b_small.sh [dbscout.waste_penalty=0.05]
```

| | `GYM=skyrl` | `GYM=dbscout` |
|---|---|---|
| Python module | `skyrl.train.entrypoints.main_base` | `dbscout.gym.skyrl_entrypoint` |
| `environment.env_class` | `text2sql` | `dbscout_sql` |
| Extra environment | — | `PYTHONPATH=<repo>/src`, `SKYRL_PYTHONPATH_EXPORT=1` |

What SkyRL v0.3.0 does and what the entrypoint does about it:

- **Envs are found by id in skyrl-gym's registry** (`skyrl_gym.make(env_class, env_config=…, extras=row)`, in `skyrl_gym_generator.py`). The entrypoint registers `dbscout_sql` inside the Ray task that runs the trainer, which is SkyRL's own pattern for a custom env (`examples/train/multiply/main_multiply.py`). The generator steps envs in a thread pool in that same process.
- **A row's own `env_class` overrides `environment.env_class`** (`prepare_generator_input`, `skyrl/train/generators/utils.py`), and every row of SkyRL's and dbscout's parquet files says `text2sql`. So changing only the config would have silently kept skyrl-gym. The entrypoint drops the column from the train and eval datasets, so the config decides. The in-training Spider eval therefore also uses the gym's scores, which includes the change to the format rule.
- **The config is strict**, so `environment.skyrl_gym.dbscout_sql` can't exist. The gym's own settings are `dbscout.*` arguments, split off before SkyRL parses the rest. The database root is SkyRL's `environment.skyrl_gym.text2sql.db_path`, which the script already sets. The settings are bound into the registered entry point.
- **Imports.** The env imports skyrl-gym, which is already a dbscout dependency, so it runs and is tested on the Mac. Only `skyrl_entrypoint.py` imports SkyRL's trainer and Ray, and only the pod's `$SKYRL_VENV` runs it. SkyRL forwards `PYTHONPATH` to its Ray workers only with `SKYRL_PYTHONPATH_EXPORT=1`. No new dependency.

Per-episode metrics are logged as `environment/<key>`: `outcome_<outcome>` shares, `near_miss_score`, `queries`, `repeated_queries`, `timed_out_queries`, `wasted_queries`.

## Free check: the recorded BIRD dev answers, rescored

`scripts/train/rescore_episodes.py` replays each recorded episode through `DbscoutSqlEnv` on the Mac (`PYTHONHASHSEED=0`, the runs' seed). That reruns every exploration query and scores the answer with the gym. The replayed observations matched the recorded ones in all but 3 of 4,602 episodes, comparing lines in any order (set order differs between the pod's Python 3.12 and the Mac's 3.11). Two of the 3 hit the 5 s limit on the pod and finished on the Mac. The third reads `julianday('now')`. Exact matches agree with `answer_correct` on every episode whose format passes. About 1 minute per run on 8 processes.

| 1,534 BIRD dev questions | Base model | Launch 4 | Launch 5 |
|---|---:|---:|---:|
| Exact (1.0) | 896 | 896 | 890 |
| Well-formed, wrong | 615 | 620 | 630 |
| … scoring 0 | 388 | 407 | 397 |
| … near miss [0.0, 0.1) | 41 | 36 | 35 |
| … near miss [0.1, 0.2) | 27 | 30 | 34 |
| … near miss [0.2, 0.3) | 90 | 79 | 100 |
| … near miss [0.3, 0.4) | 32 | 30 | 30 |
| … near miss [0.4, 0.5] | 37 | 38 | 34 |
| −1 (skyrl-gym → gym) | 33 → 23 | 44 → 18 | 24 → 14 |
| … of skyrl-gym's −1, now exact | 6 | 17 | 7 |
| Mean score (skyrl-gym → gym) | 0.559 → 0.606 | 0.544 → 0.607 | 0.560 → 0.608 |

So 37% of the wrong answers that have a `<solution>` now score above 0 (median 0.25), and 63% still score 0. The −1s that remain: no `<solution>` (18 / 13 / 10) and broken solutions (5 / 5 / 4). The rest of skyrl-gym's −1s came from the `<think>`-after-observation rule. 6 / 17 / 7 of them were right answers.

Near misses by kind (base model; launches 4 and 5 are alike):

| Kind | Count | Scores |
|---|---:|---|
| Extra columns | 72 | 0.004–0.375, mean 0.20 |
| Same columns, extra rows (superset) | 41 | 0.003–0.498, mean 0.28 |
| Missing columns | 34 | 0.067–0.375, mean 0.25 |
| Columns partly aligned | 28 | 0.012–0.333, mean 0.23 |
| Same columns, missing rows (subset) | 27 | 0.000–0.478, mean 0.28 |
| Same columns, some rows right | 15 | 0.005–0.496, mean 0.16 |
| Columns reordered | 10 | 0.5 |

**A real near miss**, bird-dev-720, 0.478: "full names of superheroes with over 15 super powers". The answer groups by `s.id` instead of `full_name`: 65 of the correct 71 names, no wrong ones.

**A wild miss**, bird-dev-30, 0: "cities with the 5 lowest K-12 enrollments". The answer orders single schools instead of summing per city, and none of its 3 cities are among the correct 5.

**Highest-scoring wrong answers, checked for supersets and dumps:**
- Supersets near 0.5 are real near misses. bird-dev-805, 0.498: one extra name (`'-'`) beyond the correct 107, from a missing `IS NOT NULL`. bird-dev-1118, 0.483: 9,172 names against 8,557, for a cutoff written as `> 34 * 365.25` days instead of `/ 365 >= 35`.
- Table dumps don't score: answers with at least 10× the correct row count (12–17 per run) scored at most 0.091, except 2 in the base model's results that reached 0.25. bird-dev-851 returns `(circuit, position)` in 216 rows, all 18 correct positions among them (a weakness above). bird-dev-1213 returns the raw ALP value (25 rows) where a normal/abnormal label was asked for; only its patient ID column aligns, and it is right.
- 0.25 from coincidence: bird-dev-861 (small integers, above).

**Waste in the recorded transcripts** (from the recorded observations, not the Mac's replay):

| | Base model | Launch 4 | Launch 5 |
|---|---:|---:|---:|
| Queries run | 1,757 | 1,826 | 1,611 |
| Exact repeats | 26 in 21 episodes | 8 in 8 | 7 in 5 |
| Stopped at 5 s | 4 in 4 episodes | 5 in 4 | 5 in 5 |

Waste is rare: 0.7–1.7% of queries. A penalty would change little, so it stays off.

## GPU check (not run): how many groups stay tied?

The question: with the base model answering about 200 BIRD train questions 5 times each, how many 5-sample groups still tie under the gym's scores? Of those, how many are all right and how many are all wrong? That is what the filter and the near-miss score are meant to fix.

Plan, cheapest first:

1. **Code (Mac, free).** Give `dbscout eval` two options. `--questions <parquet>` loads rows from a training parquet (prompt, db_id, gold SQL, `extra_info.index`) instead of BIRD dev. `--samples 5` runs each question 5 times, as `<id>#<k>`. Take a seeded sample of 200 from the 8,318 BIRD train questions under SkyRL's 6,000-token prompt limit, written as a parquet.
2. **Pod: one RTX 4090** ($0.89/h), as for the BIRD dev baseline. `just setup`, then unzip BIRD train's databases from `data.zip` (`dbscout.setup bird-train-dbs`), then `just serve`. Then run `dbscout eval --engine vllm --questions sample200.parquet --samples 5 --max-turns 6` with training's sampling: T 0.6, top-p 0.95, 3,000 tokens per turn, the conversation layout. 1,000 episodes at about 2.2 s each with 32 in flight (BIRD dev: 1,534 in 56 min) takes about 37 min. Setup, including the 22.2 GB `data.zip`, takes about 20–25 min. Total about 1–1.25 h, **about $1–1.50**. Copy `episodes.jsonl` back and delete the pod.
3. **Mac (free).** The Mac already has BIRD train's databases. Rescore with `rescore_episodes.py`, given the rows' gold SQL. Count per question: exact passes (that is the pass-rate file for the filter), and whether all 5 scores tie, split into all exact, all wrong with equal scores, and all −1. Compare with skyrl-gym's scores of the same episodes.

Alternative: SkyRL's eval-only entrypoint (`skyrl.train.entrypoints.main_generate`, `generator.eval_n_samples_per_prompt=5`, results dumped per sample) uses the training generator itself. But this script's 8×H100 layout costs about $35/h, so about $15–20, and it would also need the gym's registration in that entrypoint.

What to decide from it: if near misses untie most of the all-wrong groups, keep the 0-of-5 questions and drop only the 5-of-5 ones. Otherwise apply the filter as written.
