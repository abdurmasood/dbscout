"""Compares BIRD dev eval runs with a baseline run on the same questions.

For each run: the baseline's three headline numbers (answer correct, SkyRL correct =
right with good format, format OK), the paired difference in answer accuracy from
the baseline with its standard error, turn-limit and length-limit hits, and the
share of final answers whose SQL the model ran first in an earlier <sql> block.

A turn-limit hit is an episode that used every turn without a <solution>. A
length-limit hit is a model turn cut at the 3,000-token limit. Runs record those
(length_limited_turns); older runs don't, so every run's turns are also re-counted
with the model's tokenizer, which the recorded runs check.

    uv run python scripts/eval/compare_runs.py runs/qwen3-4b-bird-dev-vllm-multiturn \
        runs/cheap-checks-20261215/cheap-checks-greedy-bird-dev ... > comparison.json
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from dbscout.cli import model_snapshot
from dbscout.gym.replay import split_transcript

_SQL_BLOCK = re.compile(r"<sql>(.*?)</sql>", re.DOTALL)
# A turn this long was cut at max_tokens (3,000): re-tokenizing generated text can
# differ from the generated ids by a few tokens.
LENGTH_LIMIT_TOKENS = 2950


def load_run(run_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """A run's manifest config and its records by question id."""
    config = json.loads((run_dir / "manifest.json").read_text())["config"]
    with (run_dir / "episodes.jsonl").open() as file:
        records = {r["example_id"]: r for r in map(json.loads, file)}
    return config, records


def normalize_sql(sql: str) -> str:
    """SQL with whitespace collapsed and trailing semicolons dropped."""
    return " ".join(sql.split()).rstrip("; ")


def final_sql_was_run(record: dict[str, Any]) -> bool:
    """Whether the final SQL also appears in an earlier <sql> block."""
    final = normalize_sql(record["final_sql"])
    turns, _ = split_transcript(record["transcript"])
    earlier = "".join(turns[:-1])
    return any(normalize_sql(sql) == final for sql in _SQL_BLOCK.findall(earlier))


def paired_difference(
    run: dict[str, dict[str, Any]], baseline: dict[str, dict[str, Any]]
) -> tuple[float, float, int, int]:
    """Mean answer-accuracy difference over the shared questions, its SE, flips."""
    shared = sorted(run.keys() & baseline.keys())
    diffs = [
        int(run[q]["answer_correct"]) - int(baseline[q]["answer_correct"])
        for q in shared
    ]
    mean = sum(diffs) / len(diffs)
    variance = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
    return mean, math.sqrt(variance / len(diffs)), diffs.count(1), diffs.count(-1)


def summarize_run(
    config: dict[str, Any],
    records: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    count_tokens: Any,
) -> dict[str, Any]:
    """The comparison numbers of one run."""
    rows = list(records.values())
    count = len(rows)
    max_turns = config["max_turns"]
    answered = [r for r in rows if r["final_sql"] is not None]
    long_turns = [
        sum(
            count_tokens(turn) >= LENGTH_LIMIT_TOKENS
            for turn in split_transcript(r["transcript"])[0]
        )
        for r in rows
    ]
    mean, se, gained, lost = paired_difference(records, baseline)
    recorded = [r["length_limited_turns"] for r in rows if "length_limited_turns" in r]
    return {
        "questions": count,
        "temperature": config["sampling"]["temperature"],
        "prompt_variant": config.get("prompt_variant", "skyrl"),
        "system_prompt_sha256": config["system_prompt_sha256"],
        "answer_correct": sum(r["answer_correct"] for r in rows) / count,
        "skyrl_correct": sum(r["reward"] == 1.0 for r in rows) / count,
        "format_ok": sum(r["format_ok"] for r in rows) / count,
        "paired_diff": mean,
        "paired_se": se,
        "flips_to_right": gained,
        "flips_to_wrong": lost,
        "turn_limit_hits": sum(
            r["turns"] == max_turns and r["final_sql"] is None for r in rows
        ),
        "no_solution": count - len(answered),
        "avg_turns": sum(r["turns"] for r in rows) / count,
        "avg_tool_calls": sum(r["tool_calls"] for r in rows) / count,
        "length_limited_turns_recorded": sum(recorded) if recorded else None,
        "length_limited_episodes_recorded": (
            sum(n > 0 for n in recorded) if recorded else None
        ),
        "length_limited_turns_counted": sum(long_turns),
        "length_limited_episodes_counted": sum(n > 0 for n in long_turns),
        "final_sql_run_first": sum(map(final_sql_was_run, answered)) / len(answered),
        "sql_timeouts": sum("SQL Timeout" in r["transcript"] for r in rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("baseline", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_snapshot("Qwen/Qwen3-4B"))

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False))

    _, baseline = load_run(args.baseline)
    result = {
        str(run_dir): summarize_run(*load_run(run_dir), baseline, count_tokens)
        for run_dir in [args.baseline, *args.runs]
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
