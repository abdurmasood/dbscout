"""Replays saved BIRD dev runs through dbscout's built-in vote (`dbscout eval --attempts`).

Each question's attempts are its records in the given runs, in run order, as if
`dbscout eval --attempts N` had generated them. They go through
dbscout.eval.runner.vote, the step VotingRunner runs after generating: each final SQL
is re-run on the question's database and the rule picks by those rows alone. A pick
is scored by its run's recorded answer_correct.

Scores the frozen backup rule (the built-in default) and the plain vote. Writes
OUTPUT/questions.jsonl (picks per question) and OUTPUT/summary.json.

    uv run python scripts/eval/replay_vote.py ~/data/sql/db_files/data OUTPUT \\
        runs/qwen3-4b-bird-dev-vllm-multiturn \\
        runs/cheap-checks-20261215/cheap-checks-vote-s{1,2,3,4}-bird-dev
"""

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from dbscout.data.bird import load_bird_dev
from dbscout.data.databases import build_bird_dev_root
from dbscout.data.example import Example
from dbscout.eval.pick import FROZEN_BACKUP, PLAIN_VOTE
from dbscout.eval.runner import EpisodeRecord, vote

BIRD_DEV = Path("bird") / "dev_20240627"
RULES = {"frozen_backup": FROZEN_BACKUP, "plain_vote": PLAIN_VOTE}


def attempt_record(saved: dict[str, Any]) -> EpisodeRecord:
    """A saved episode as a record; runs before length_limited_turns lack it."""
    # The transcript plays no part in the vote; dropping it keeps workers light.
    return EpisodeRecord(**{"length_limited_turns": 0} | saved | {"transcript": ""})


def replay_question(
    question: tuple[Example, list[EpisodeRecord], Path],
) -> dict[str, Any]:
    """Votes on one question's attempts under each rule."""
    example, attempts, db_root = question
    out: dict[str, Any] = {"question": example.id}
    for name, rule in RULES.items():
        voted = vote(example, attempts, db_root, rule)
        out[name] = {"picked": voted.picked, "correct": voted.answer_correct}
    out["attempt_rows"] = list(voted.attempt_rows)
    out["attempt_correct"] = [a.answer_correct for a in attempts]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    dev = args.data_root / BIRD_DEV
    examples = load_bird_dev(dev / "dev.json", args.data_root / "dev_bird.json")
    args.output.mkdir(parents=True, exist_ok=True)
    db_root = args.output / "db_root"
    if not db_root.exists():
        build_bird_dev_root(dev / "dev_databases", db_root)
    runs = []
    for run_dir in args.run_dirs:
        with (run_dir / "episodes.jsonl").open() as file:
            runs.append({r["example_id"]: r for r in map(json.loads, file)})
    questions = [
        (example, [attempt_record(run[example.id]) for run in runs], db_root)
        for example in examples
    ]
    print(f"{len(questions)} questions, {len(runs)} attempts each", flush=True)

    rows = []
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        (args.output / "questions.jsonl").open("w") as out,
    ):
        for number, row in enumerate(
            pool.map(replay_question, questions, chunksize=8), start=1
        ):
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            if number % 250 == 0:
                print(f"{number}/{len(questions)} questions", flush=True)

    n = len(rows)
    summary = {
        "questions": n,
        "attempts": len(runs),
        "runs": [str(run_dir) for run_dir in args.run_dirs],
        "single_try": 100
        * sum(sum(r["attempt_correct"]) for r in rows)
        / (n * len(runs)),
        "best_of_n": 100 * sum(any(r["attempt_correct"]) for r in rows) / n,
    } | {name: 100 * sum(r[name]["correct"] for r in rows) / n for name in RULES}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
