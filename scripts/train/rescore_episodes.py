"""Rescores recorded BIRD dev episodes with the gym's reward (docs/gym-v1.md).

Replays each episode of a `dbscout eval` run through dbscout.gym (replay.py): every
exploration query runs again on the local BIRD dev databases, each observation is
checked against the recorded one, and the answer is scored with the gym's rules.
Free: no model, no GPU. Writes one JSON line per episode and prints a summary.

    PYTHONHASHSEED=0 uv run python scripts/train/rescore_episodes.py \
        ~/data/sql/db_files/data/bird/dev_20240627/dev.json \
        ~/data/sql/db_files/bird_dev_root runs/<run>/episodes.jsonl rescored.jsonl

PYTHONHASHSEED must be the run's (manifest.json's pythonhashseed; 0 for every run so
far): observations list distinct rows in Python's set order, which depends on it.
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

from dbscout.gym.replay import replay
from dbscout.gym.settings import GymSettings

# The width of one bin of the near-miss histogram.
_BIN = 0.1


def rescore(
    record: dict[str, Any], gold: dict[str, dict[str, Any]], settings: GymSettings
) -> dict[str, Any]:
    """Replays one recorded episode and returns its old and new scores."""
    question = gold[record["example_id"]]
    extras = {
        "db_id": question["db_id"],
        "data": "bird",
        "reward_spec": {"ground_truth": question["SQL"]},
        "max_turns": question["max_turns"],
    }
    result = replay(record["transcript"], extras, settings)
    waste = result.result.waste
    return {
        "example_id": record["example_id"],
        "difficulty": record["difficulty"],
        "final_sql": record["final_sql"],
        "skyrl_reward": record["reward"],
        "answer_correct": record["answer_correct"],
        "outcome": result.result.score.outcome.value,
        "score": result.result.score.value,
        "reward": result.result.reward,
        "queries": waste.queries,
        "repeated_queries": waste.repeats,
        "timed_out_queries": waste.timeouts,
        "wasted_queries": waste.wasted,
        "recorded_timeouts": result.recorded_timeouts,
        "observations_match": result.observations_match,
    }


def summarize(rows: list[dict[str, Any]]) -> str:
    """The outcome counts, the near-miss histogram and the waste counts."""
    outcomes = Counter(row["outcome"] for row in rows)
    near = [row["score"] for row in rows if row["outcome"] == "near_miss"]
    bins = Counter(min(int(score / _BIN), 4) for score in near)
    lines = [f"episodes\t{len(rows)}"]
    lines += [f"outcome {name}\t{count}" for name, count in outcomes.most_common()]
    lines += [
        f"near miss [{k * _BIN:.1f}, {(k + 1) * _BIN:.1f}{']' if k == 4 else ')'}\t{bins[k]}"
        for k in range(5)
    ]
    lines.append(f"skyrl -1\t{sum(row['skyrl_reward'] == -1.0 for row in rows)}")
    lines.append(f"gym -1\t{sum(row['score'] == -1.0 for row in rows)}")
    keys = ("queries", "repeated_queries", "timed_out_queries", "recorded_timeouts")
    for key in keys:
        episodes = sum(row[key] > 0 for row in rows)
        lines.append(f"{key}\t{sum(row[key] for row in rows)} in {episodes} episodes")
    mismatched = sum(not row["observations_match"] for row in rows)
    lines.append(f"observation mismatches\t{mismatched}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dev_json", type=Path, help="BIRD's dev.json")
    parser.add_argument("db_root", type=Path, help="BIRD dev root in SkyRL's layout")
    parser.add_argument("episodes", type=Path, help="a run's episodes.jsonl")
    parser.add_argument("output", type=Path, help="where to write the rescored lines")
    parser.add_argument("--max-turns", type=int, default=5, help="the run's max_turns")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    gold = {
        f"bird-dev-{row['question_id']}": {**row, "max_turns": args.max_turns}
        for row in json.loads(args.dev_json.read_text(encoding="utf-8"))
    }
    records = [json.loads(line) for line in args.episodes.open(encoding="utf-8")]
    score_one = partial(rescore, gold=gold, settings=GymSettings(str(args.db_root)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score_one, records, chunksize=8))
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row) + "\n")
    print(summarize(rows), file=sys.stderr)


if __name__ == "__main__":
    main()
