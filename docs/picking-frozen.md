# Smarter picking among 5 answers: frozen rules

Frozen 2026-12-15, before any picking rule was scored on BIRD dev. Everything below
was designed, compared and chosen on the BIRD train screen only (8,318 questions × 5
answers, from `runs/bird-train-screen-20261215/`). The same text is at
`runs/cheap-checks-20261215/picking-frozen.md`; `runs/` is not tracked by git, so this
copy is the one committed.

## The rules

Code: `src/dbscout/eval/pick.py` (`FROZEN_MAIN`, `FROZEN_BACKUP`), tests in
`tests/test_pick.py`.

| | Rule |
|---|---|
| Main | 1. An empty result or a lone NULL row doesn't vote, unless no other answer returned rows. 2. Answers are grouped loosely: rows equal once column order is ignored and floats are rounded to 4 places. The group outputs its most common exact answer. 3. Ties between groups with equal votes go, in order, to: more answers whose final SQL was run in an earlier `<sql>` block; fewer answers that hit the turn or 3,000-token limit; fewer turns; fewer columns; then the earliest answer. |
| Backup | An empty result doesn't vote, unless all answers that returned rows are empty. Otherwise the plain vote. |

The plain vote is the comparison: exact rows, errors and no-answers don't vote, the
biggest group wins, a tie goes to the earliest answer.

## How they were chosen

- Train split by database, seed 0: 49 design databases (5,497 questions), 20 held out
  (2,821 questions). Held-out databases are in
  `runs/cheap-checks-20261215/picking/train-rules/rules.json`.
- 23 rules compared on the design part (`scripts/eval/pick_rules.py`, full table in
  `runs/cheap-checks-20261215/picking/train-rules/rules.md`).
- Main = the best on the design part. Checked on the held-out databases.
- Backup = the simplest rule with a clear gain. It never made a right vote wrong on
  train.

## Train scores (change vs the plain vote, points, paired SE)

| Rule | Design | Held out | All train | Flips +/− (all) |
|---|---:|---:|---:|---|
| Plain vote (accuracy) | 62.36% | 65.40% | 63.39% | |
| Main | +0.87 (0.15) | +0.92 (0.22) | +0.89 (0.13) | +92 / −18 |
| Backup | +0.62 (0.11) | +0.60 (0.15) | +0.61 (0.09) | +51 / −0 |

Single try 60.81%, best of 5 70.45% on all train.

## The BIRD dev test, done once after this file is committed

- Answers: check 4's 5 answers per question, in this order:
  `runs/qwen3-4b-bird-dev-vllm-multiturn` (answer 1), then
  `runs/cheap-checks-20261215/cheap-checks-vote-s1..s4-bird-dev`.
- Features: `scripts/eval/pick_features.py runs ~/data/sql/db_files/data OUT <those 5>`.
- Score: `scripts/eval/pick_rules.py OUT/features.jsonl OUT --max-turns 5 --frozen`.
  This scores only the plain vote, the main rule and the backup.
- Comparison: the plain vote, 60.63% in check 4.
- A real gain: +1 point or more and at least 2 SE.

Expectation, written before the test: the main rule gained +0.89 on train. That is
below the +1 point bar, so a pass on BIRD dev is unlikely, unless dev differs from
train. The expected SE on 1,534 questions is about 0.3.
