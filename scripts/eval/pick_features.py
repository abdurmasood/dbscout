"""Per-answer features for picking among several tries, without the correct answer.

Re-runs each try's final SQL read-only as majority_vote.py does, and writes one JSON
line per question to OUTPUT/features.jsonl with, for each try:

- what its rows look like: status (rows / error / no_answer), fingerprints of the
  exact rows (a set of tuples, as SkyRL grades), of the rows with each row's values
  sorted (column order ignored) and of those with floats rounded to 4 places, and
  the row and column counts;
- how the episode went: turns, SQL calls, SQL errors, whether the transcript passes
  SkyRL's format check, whether the final SQL was run in an earlier <sql> block,
  the longest model turn in tokens (3,000 is the limit) and the final SQL itself;
- gold_correct: whether the exact rows match the correct SQL's. Only for scoring a
  rule; a rule must never read it.

    uv run --with pyarrow python scripts/eval/pick_features.py screen \\
        runs/bird-train-screen-20261215/shards/pool.parquet ~/data/bird_train \\
        runs/bird-train-screen-20261215/merged/episodes.jsonl OUTPUT
    uv run python scripts/eval/pick_features.py runs ~/data/sql/db_files/data OUTPUT \\
        BASELINE_RUN RUN2 ...
"""

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from compare_runs import final_sql_was_run
from majority_vote import (
    BIRD_DEV,
    BIRD_TRAIN_DATABASES,
    TryStatus,
    answer_rows,
    run_rows,
)

from dbscout.cli import model_snapshot
from dbscout.data.bird import load_bird_dev
from dbscout.data.questions import examples_from_rows
from dbscout.gym.replay import split_transcript

FLOAT_PLACES = 4


def canonical(item: Any) -> Any:
    """One form for values Python counts as equal (True == 1 == 1.0), as grading does."""
    if isinstance(item, bool):
        return int(item)
    if isinstance(item, float) and item.is_integer():
        return int(item)
    return item


def fingerprint(rows: frozenset) -> str:
    """A stable digest of a set of rows (Python's hash is seeded per process).

    Rows equal under Python equality, which is how SkyRL and the plain vote compare
    them, get the same digest.
    """
    text = "\n".join(sorted(repr(tuple(map(canonical, row))) for row in rows))
    return hashlib.blake2b(text.encode(), digest_size=12).hexdigest()


def column_free(rows: frozenset, places: int | None = None) -> frozenset:
    """The rows with each row's values sorted, so column order no longer matters."""

    def value(item: Any) -> Any:
        item = canonical(item)
        return (
            round(item, places)
            if places is not None and isinstance(item, float)
            else item
        )

    return frozenset(tuple(sorted((value(v) for v in row), key=repr)) for row in rows)


def episode_features(record: dict[str, Any], count_tokens: Any) -> dict[str, Any]:
    """Gold-free facts about one recorded try."""
    turns, _ = split_transcript(record["transcript"])
    answered = record["final_sql"] is not None
    return {
        "final_sql": record["final_sql"],
        "turns": record["turns"],
        "tool_calls": record["tool_calls"],
        "sql_errors": record["sql_errors"],
        "format_ok": record["format_ok"],
        "run_first": answered and final_sql_was_run(record),
        "max_turn_tokens": max(count_tokens(turn) for turn in turns),
        "recorded_correct": bool(record["answer_correct"]),
    }


def score_question(question: dict[str, Any]) -> dict[str, Any]:
    """Re-runs one question's tries and adds their row features."""
    gold = run_rows(question["db_file"], question["gold_sql"])
    tries = []
    for features in question["tries"]:
        status, rows = answer_rows(question["db_file"], features["final_sql"])
        found = status is TryStatus.ROWS
        tries.append(
            features
            | {
                "status": status.value,
                "exact": fingerprint(rows) if found else None,
                "loose": fingerprint(column_free(rows)) if found else None,
                "loose_round": (
                    fingerprint(column_free(rows, FLOAT_PLACES)) if found else None
                ),
                "n_rows": len(rows) if found else None,
                "n_cols": max((len(row) for row in rows), default=0) if found else None,
                "gold_correct": found and gold is not None and rows == gold,
            }
        )
    return {
        "question": question["question"],
        "db_id": question["db_id"],
        "gold_failed": gold is None,
        "tries": tries,
    }


def screen_questions(
    pool: Path, data_root: Path, episodes: Path, count_tokens: Any
) -> list[dict[str, Any]]:
    """The screen's questions with their tries in try order."""
    import pyarrow.parquet as pq

    examples = {e.id: e for e in examples_from_rows(pq.read_table(pool).to_pylist())}
    tries: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    with episodes.open() as file:
        for line in file:
            record = json.loads(line)
            question_id, _, k = record["example_id"].rpartition("#")
            tries[question_id].append((int(k), episode_features(record, count_tokens)))
    databases = data_root / BIRD_TRAIN_DATABASES
    return [
        {
            "question": question_id,
            "db_id": examples[question_id].db_id,
            "db_file": str(
                databases
                / examples[question_id].db_id
                / f"{examples[question_id].db_id}.sqlite"
            ),
            "gold_sql": examples[question_id].gold_sql,
            "tries": [features for _, features in sorted(records, key=lambda t: t[0])],
        }
        for question_id, records in sorted(tries.items())
    ]


def run_questions(
    data_root: Path, run_dirs: list[Path], count_tokens: Any
) -> list[dict[str, Any]]:
    """BIRD dev questions with one try per run, in run order."""
    dev = data_root / BIRD_DEV
    examples = load_bird_dev(dev / "dev.json", data_root / "dev_bird.json")
    runs = []
    for run_dir in run_dirs:
        with (run_dir / "episodes.jsonl").open() as file:
            runs.append({r["example_id"]: r for r in map(json.loads, file)})
    return [
        {
            "question": example.id,
            "db_id": example.db_id,
            "db_file": str(
                dev / "dev_databases" / example.db_id / f"{example.db_id}.sqlite"
            ),
            "gold_sql": example.gold_sql,
            "tries": [episode_features(run[example.id], count_tokens) for run in runs],
        }
        for example in examples
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sources = parser.add_subparsers(dest="source", required=True)
    screen = sources.add_parser("screen")
    screen.add_argument("pool", type=Path)
    screen.add_argument("data_root", type=Path)
    screen.add_argument("episodes", type=Path)
    screen.add_argument("output", type=Path)
    runs = sources.add_parser("runs")
    runs.add_argument("data_root", type=Path)
    runs.add_argument("output", type=Path)
    runs.add_argument("run_dirs", type=Path, nargs="+")
    for source in (screen, runs):
        source.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_snapshot("Qwen/Qwen3-4B"))

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    questions = (
        screen_questions(args.pool, args.data_root, args.episodes, count_tokens)
        if args.source == "screen"
        else run_questions(args.data_root, args.run_dirs, count_tokens)
    )
    print(f"{len(questions)} questions loaded", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        (args.output / "features.jsonl").open("w") as out,
    ):
        for number, row in enumerate(
            pool.map(score_question, questions, chunksize=8), start=1
        ):
            out.write(json.dumps(row) + "\n")
            if number % 1000 == 0:
                print(f"{number}/{len(questions)} questions", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
