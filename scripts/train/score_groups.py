"""Scores each GRPO group of a multi-sample eval twice: skyrl-gym's and gym v1's rules.

Takes a `dbscout eval --questions <parquet> --samples N` run and replays every
episode on the local databases (dbscout.gym.replay): once through skyrl-gym 0.4.0's
SQLEnv (+1 / 0 / -1) and once through DbscoutSqlEnv (gym v1). Then sorts each
question's N scores into dbscout.gym.groups' kinds, per scoring. Writes, to OUTPUT:

- rescored.jsonl: one line per episode, both scores and the gym's outcome.
- pass_rates.jsonl: exact matches per question, keyed by extra_info.index, the
  input of scripts/train/filter_by_pass_rate.py.
- groups.json: the counts printed at the end.

Needs pyarrow (`uv run --with pyarrow`) and PYTHONHASHSEED=0, the run's seed:

    PYTHONHASHSEED=0 uv run --with pyarrow python scripts/train/score_groups.py \
        sample200.parquet ~/data/bird_train runs/<run>/episodes.jsonl runs/<run>/scored
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from omegaconf import DictConfig
from skyrl_gym.envs.sql.env import SQLEnv
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.data.questions import examples_from_rows
from dbscout.gym.groups import GroupKind, classify, question_of
from dbscout.gym.replay import replay, split_transcript
from dbscout.gym.scoring import EXACT_SCORE
from dbscout.gym.settings import GymSettings

GRADING_TIMEOUT_S = 30


def skyrl_score(transcript: str, extras: dict[str, Any], db_path: str) -> float:
    """Replays the episode's turns through skyrl-gym's own SQLEnv; its final reward."""
    turns, _ = split_transcript(transcript)
    env = SQLEnv(DictConfig({"db_path": db_path}), extras=dict(extras))
    for number, turn in enumerate(turns, start=1):
        output = env.step(turn)
        if output["done"] != (number == len(turns)):
            raise ValueError(f"skyrl-gym ends at turn {number} of {len(turns)}")
    return float(output["reward"])


def score_episode(
    record: dict[str, Any], extras_by_question: dict[str, dict[str, Any]], db_path: str
) -> dict[str, Any]:
    """Both scores of one recorded episode."""
    extras = extras_by_question[question_of(record["example_id"])]
    gym = replay(record["transcript"], extras, GymSettings(db_path))
    return {
        "example_id": record["example_id"],
        "recorded_reward": record["reward"],
        "skyrl": skyrl_score(record["transcript"], extras, db_path),
        "gym": gym.result.score.value,
        "outcome": gym.result.score.outcome.value,
        "final_sql": record["final_sql"],
        "observations_match": gym.observations_match,
    }


def one_value_result(db_file: str, gold_sql: str) -> bool:
    """Whether the correct SQL returns a single value (one row, one column)."""
    _, _, rows, _, _ = execute_sql_wrapper_single(
        db_file, gold_sql, GRADING_TIMEOUT_S, ""
    )
    return rows is not None and len(rows) == 1 and len(next(iter(rows))) == 1


def summarize_groups(
    rows: list[dict[str, Any]], one_value: dict[str, bool]
) -> dict[str, Any]:
    """Group kinds per scoring, and what gym v1 does to skyrl-gym's all-wrong groups."""
    by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_question[question_of(row["example_id"])].append(row)
    kinds = {
        scoring: {
            question: classify([row[scoring] for row in samples])
            for question, samples in by_question.items()
        }
        for scoring in ("skyrl", "gym")
    }
    old_wrong = [q for q, kind in kinds["skyrl"].items() if kind is GroupKind.ALL_WRONG]
    untied = [q for q in old_wrong if kinds["gym"][q] is GroupKind.MIXED]
    return {
        "questions": len(by_question),
        "episodes": len(rows),
        "skyrl": dict(Counter(kind.value for kind in kinds["skyrl"].values())),
        "gym": dict(Counter(kind.value for kind in kinds["gym"].values())),
        "skyrl_all_wrong": len(old_wrong),
        "skyrl_all_wrong_untied_by_gym": len(untied),
        "skyrl_all_wrong_one_value": sum(one_value[q] for q in old_wrong),
        "skyrl_all_wrong_one_value_still_tied": sum(
            one_value[q] for q in old_wrong if q not in untied
        ),
        "skyrl_all_wrong_untied_examples": sorted(untied),
        "recorded_vs_replayed_skyrl_differ": sum(
            row["recorded_reward"] != row["skyrl"] for row in rows
        ),
        "observation_mismatches": sum(not row["observations_match"] for row in rows),
    }


def pass_rates(rows: list[dict[str, Any]], index_of: dict[str, int]) -> list[dict]:
    """Exact matches (gym score 1.0) per question, keyed by extra_info.index."""
    passes: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        passes[question_of(row["example_id"])].append(row["gym"] == EXACT_SCORE)
    return [
        {"index": index_of[q], "passes": sum(hits), "samples": len(hits)}
        for q, hits in sorted(passes.items(), key=lambda item: index_of[item[0]])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("questions", type=Path, help="the parquet the run used")
    parser.add_argument("db_root", type=Path, help="database root in SkyRL's layout")
    parser.add_argument("episodes", type=Path, help="the run's episodes.jsonl")
    parser.add_argument("output", type=Path, help="folder for the results")
    parser.add_argument("--max-turns", type=int, default=6, help="the run's max_turns")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        sys.exit("set PYTHONHASHSEED=0, the run's seed")

    table_rows = pq.read_table(args.questions).to_pylist()
    examples = examples_from_rows(table_rows)
    index_of = {
        e.id: row["extra_info"]["index"] for e, row in zip(examples, table_rows)
    }
    extras = {
        e.id: {
            "db_id": e.db_id,
            "data": e.data_source.value,
            "reward_spec": {"ground_truth": e.gold_sql},
            "max_turns": args.max_turns,
        }
        for e in examples
    }
    db_path = str(args.db_root)
    records = [json.loads(line) for line in args.episodes.open(encoding="utf-8")]
    score_one = partial(score_episode, extras_by_question=extras, db_path=db_path)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(score_one, records, chunksize=4))
    one_value = {
        e.id: one_value_result(
            SQLEnv(DictConfig({"db_path": db_path}), extras=extras[e.id]).db_file,
            e.gold_sql,
        )
        for e in examples
    }

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "rescored.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    with (args.output / "pass_rates.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(rate) + "\n" for rate in pass_rates(rows, index_of))
    summary = summarize_groups(rows, one_value)
    (args.output / "groups.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in summary.items() if not k.endswith("examples")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
