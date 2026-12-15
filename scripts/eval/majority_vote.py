"""Majority vote over several tries per question, rescored on the local databases.

Re-runs each try's final SQL read-only, with SkyRL's grading timeout (30 s) and row
comparison (a set of row tuples), groups each question's tries by the rows they
return, and scores the biggest group's rows against the correct SQL's rows. Tries
that errored or gave no answer don't vote; ties go to the group holding the earliest
try (dbscout.eval.vote).

Writes, to OUTPUT:

- questions.jsonl: one line per question: each try's status and correctness (re-run
  and as recorded), the vote, and whether it is right.
- summary.json: the numbers printed at the end.

Two sources of tries. `screen`: one multi-sample eval of a training parquet (tries
recorded as <id>#<k>); needs pyarrow (`uv run --with pyarrow`):

    uv run --with pyarrow python scripts/eval/majority_vote.py screen \
        runs/bird-train-screen-20261215/shards/pool.parquet ~/data/bird_train \
        runs/bird-train-screen-20261215/merged/episodes.jsonl \
        runs/cheap-checks-20261215/majority-vote

`runs`: several single-sample BIRD dev runs, one try each, in the order given; the
first is also the baseline the vote is compared with, question by question:

    uv run python scripts/eval/majority_vote.py runs ~/data/sql/db_files/data \
        runs/cheap-checks-20261215/vote-bird-dev BASELINE_RUN RUN2 RUN3 ...
"""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from enum import StrEnum
from pathlib import Path
from typing import Any

from skyrl_gym.envs.sql.utils import (
    execute_sql_wrapper_single,
    verify_format_and_extract,
)

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.data.bird import load_bird_dev
from dbscout.data.questions import examples_from_rows
from dbscout.eval.vote import majority_vote

GRADING_TIMEOUT_S = 30  # SkyRL's calculate_reward_single default
BIRD_TRAIN_DATABASES = Path("bird") / "train" / "train_databases"
BIRD_DEV = Path("bird") / "dev_20240627"


class TryStatus(StrEnum):
    """What a try's final SQL did when re-run."""

    ROWS = "rows"
    ERROR = "error"  # failed, timed out, or would fail SkyRL's tag check
    NO_ANSWER = "no_answer"  # no <solution>


def run_rows(db_file: str, sql: str) -> frozenset | None:
    """The rows sql returns, as SkyRL's grader sees them; None if it fails."""
    _, _, rows, _, _ = execute_sql_wrapper_single(db_file, sql, GRADING_TIMEOUT_S, "")
    return rows


def answer_rows(db_file: str, final_sql: str | None) -> tuple[TryStatus, Any]:
    """Runs a try's final SQL exactly as Episode.answer_matches grades it."""
    if final_sql is None:
        return TryStatus.NO_ANSWER, None
    well_formed = f"<think>.</think><solution>{final_sql}</solution>"
    is_valid, _, sql, _ = verify_format_and_extract(well_formed)
    if not is_valid:
        return TryStatus.ERROR, None
    rows = run_rows(db_file, sql)
    return (TryStatus.ERROR, None) if rows is None else (TryStatus.ROWS, rows)


def score_question(
    question: tuple[str, str, str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Re-runs one question's tries and votes; tries must be in try order."""
    question_id, db_file, gold_sql, tries = question
    gold = run_rows(db_file, gold_sql)
    statuses, results = [], []
    for record in tries:
        status, rows = answer_rows(db_file, record["final_sql"])
        statuses.append(status)
        results.append(rows)
    correct = [
        rows is not None and gold is not None and rows == gold for rows in results
    ]
    vote = majority_vote(results)
    return {
        "question": question_id,
        "gold_failed": gold is None,
        "tries": [record["example_id"] for record in tries],
        "status": [status.value for status in statuses],
        "correct": correct,
        "recorded_correct": [bool(record["answer_correct"]) for record in tries],
        "vote_winner": vote.winner,
        "top_votes": vote.top_votes,
        "tied": vote.tied,
        "vote_correct": vote.winner is not None and correct[vote.winner],
        "best_of_n": any(correct),
    }


def load_questions(
    pool: Path, data_root: Path, episodes: Path
) -> list[tuple[str, str, str, list[dict[str, Any]]]]:
    """Each question's id, database file, correct SQL and tries in try order."""
    import pyarrow.parquet as pq

    examples = {
        example.id: example
        for example in examples_from_rows(pq.read_table(pool).to_pylist())
    }
    tries: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with episodes.open() as file:
        for line in file:
            record = json.loads(line)
            question_id, _, k = record["example_id"].rpartition("#")
            tries[question_id].append(
                {
                    "example_id": record["example_id"],
                    "k": int(k),
                    "final_sql": record["final_sql"],
                    "answer_correct": record["answer_correct"],
                }
            )
    missing = sorted(set(tries) - set(examples))
    if missing:
        raise ValueError(f"{len(missing)} questions not in the pool, e.g. {missing[0]}")
    databases = data_root / BIRD_TRAIN_DATABASES
    return [
        (
            question_id,
            str(
                databases
                / examples[question_id].db_id
                / f"{examples[question_id].db_id}.sqlite"
            ),
            examples[question_id].gold_sql,
            sorted(records, key=lambda record: record["k"]),
        )
        for question_id, records in sorted(tries.items())
    ]


def load_bird_dev_runs(
    data_root: Path, run_dirs: list[Path]
) -> list[tuple[str, str, str, list[dict[str, Any]]]]:
    """BIRD dev questions with one try per run, in run order.

    Raises:
        ValueError: If a run lacks a question or holds several tries of one.
    """
    dev = data_root / BIRD_DEV
    examples = load_bird_dev(dev / "dev.json", data_root / "dev_bird.json")
    runs = []
    for run_dir in run_dirs:
        with (run_dir / "episodes.jsonl").open() as file:
            records = [json.loads(line) for line in file]
        by_question = {record["example_id"]: record for record in records}
        if len(by_question) != len(records) or by_question.keys() != {
            example.id for example in examples
        }:
            raise ValueError(f"{run_dir} does not hold one try per BIRD dev question")
        runs.append((run_dir.name, by_question))
    databases = dev / "dev_databases"
    return [
        (
            example.id,
            str(databases / example.db_id / f"{example.db_id}.sqlite"),
            example.gold_sql,
            [
                {
                    "example_id": f"{name}:{example.id}",
                    "final_sql": by_question[example.id]["final_sql"],
                    "answer_correct": by_question[example.id]["answer_correct"],
                }
                for name, by_question in runs
            ],
        )
        for example in examples
    ]


def paired_difference(rows: list[dict[str, Any]], key: str, other: Any) -> dict:
    """Mean over questions of row[key] minus other(row), with its standard error."""
    diffs = [float(row[key]) - other(row) for row in rows]
    mean = sum(diffs) / len(diffs)
    variance = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    return {"mean": mean, "se": math.sqrt(variance / len(diffs))}


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Single try, vote and best-of-n accuracy, agreement buckets and ties."""
    questions = len(rows)
    tries = [
        (re_run, recorded)
        for row in rows
        for re_run, recorded in zip(row["correct"], row["recorded_correct"])
    ]
    samples = {len(row["tries"]) for row in rows}
    buckets = Counter(row["top_votes"] for row in rows)
    return {
        "questions": questions,
        "tries": len(tries),
        "samples_per_question": sorted(samples),
        "agreement_with_recorded": sum(a == b for a, b in tries) / len(tries),
        "disagreements": sum(a != b for a, b in tries),
        "single_try": sum(a for a, _ in tries) / len(tries),
        "single_try_recorded": sum(b for _, b in tries) / len(tries),
        "majority_vote": sum(row["vote_correct"] for row in rows) / questions,
        "best_of_n": sum(row["best_of_n"] for row in rows) / questions,
        "top_votes": {str(k): buckets[k] for k in sorted(buckets, reverse=True)},
        "ties": sum(row["tied"] for row in rows),
        "ties_vote_correct": sum(row["tied"] and row["vote_correct"] for row in rows),
        "gold_failed": sum(row["gold_failed"] for row in rows),
        "status": dict(Counter(s for row in rows for s in row["status"])),
        "vote_minus_single_try": paired_difference(
            rows, "vote_correct", lambda row: sum(row["correct"]) / len(row["correct"])
        ),
        # The first try as recorded: for `runs`, the baseline run's own score.
        "vote_minus_first_try_recorded": paired_difference(
            rows, "vote_correct", lambda row: float(row["recorded_correct"][0])
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sources = parser.add_subparsers(dest="source", required=True)
    screen = sources.add_parser("screen", help="One multi-sample training eval.")
    screen.add_argument("pool", type=Path, help="The parquet the eval ran.")
    screen.add_argument(
        "data_root", type=Path, help="Holds bird/train/train_databases."
    )
    screen.add_argument("episodes", type=Path, help="The eval's episodes.jsonl.")
    screen.add_argument("output", type=Path)
    runs = sources.add_parser("runs", help="Several single-sample BIRD dev runs.")
    runs.add_argument("data_root", type=Path, help="OmniSQL's data folder.")
    runs.add_argument("output", type=Path)
    runs.add_argument("run_dirs", type=Path, nargs="+", help="Baseline run first.")
    for source in (screen, runs):
        source.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    questions = (
        load_questions(args.pool, args.data_root, args.episodes)
        if args.source == "screen"
        else load_bird_dev_runs(args.data_root, args.run_dirs)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        (args.output / "questions.jsonl").open("w") as out,
    ):
        for number, row in enumerate(
            pool.map(score_question, questions, chunksize=8), start=1
        ):
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            if number % 500 == 0:
                print(f"{number}/{len(questions)} questions", flush=True)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
