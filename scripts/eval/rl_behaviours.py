"""Which behaviours did RL change? Reads saved BIRD dev episodes, runs no model or SQL.

For each run it splits every transcript into turns and skyrl-gym observations
(dbscout.gym.replay.split_transcript), labels each exploring query by what came back
(rows, zero rows, SQL error or timeout), and measures:

1. Fixes after an SQL error: of episodes whose exploring queries hit an error, the
   share whose next query runs without error, and the share ending correct.
2. Retries after zero rows: of episodes with a zero-row exploring query, the share
   that run another query afterwards, and the share ending correct.
3. Answers with a tested query: whether the final SQL equals (after whitespace,
   case and trailing-semicolon normalisation) an exploring query of the same episode
   that returned rows, one that ran but returned zero rows or an error, or none.
4. Number of exploring queries: 0 / 1 / 2 / 3+ and accuracy per bucket.
5. Final SQL fails: known only when the final SQL was run while exploring; the
   episodes do not record the final SQL's own result otherwise.

Each run is compared with the first (the base model): paired by question when the
measure's denominator is every question, otherwise a two-proportion standard error.

    uv run python scripts/eval/rl_behaviours.py --out runs/rl-behaviours-20261217 \
        base=<run dir> saved=<run dir> seed42=<run dir>
"""

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from dbscout.gym.replay import split_transcript

_SQL_BLOCK = re.compile(r"<sql>(.*?)</sql>", re.DOTALL)
_OBSERVATION_BODY = re.compile(
    r"\n\n<observation>(.*)\n<reminder>You have \d+ turns left", re.DOTALL
)
_EMPTY_RESULT = "Empty DataFrame\nColumns: []\nIndex: []"  # pandas, zero rows
_INVALID_ACTION = "Your previous action is invalid."
_ERROR_PREFIXES = ("Error executing SQL", "SQL Timeout")  # as dbscout.eval.runner

# docs/results.md headlines: answer correct, share running >= 1 query, -1 count.
EXPECTED = {
    "base": (0.585, 0.894, 33),
    "saved": (0.603, 0.990, 14),
    "seed42": (0.606, 0.987, 13),
}
QUESTIONS = 1534


class Outcome(Enum):
    ROWS = "rows"
    EMPTY = "empty"
    ERROR = "error"


@dataclass(frozen=True)
class Query:
    """One exploring query the environment ran, and what came back."""

    turn: int
    sql: str
    outcome: Outcome
    timeout: bool
    observation: str


@dataclass(frozen=True)
class Parsed:
    """One episode's exploring queries and final answer."""

    example_id: str
    correct: bool
    final_sql: str | None
    queries: list[Query]
    invalid_actions: int


def normalize(sql: str) -> str:
    """SQL lowercased, whitespace collapsed, trailing semicolons dropped."""
    return " ".join(sql.lower().split()).rstrip("; ")


def classify(body: str) -> Outcome:
    if body.startswith(_ERROR_PREFIXES):
        return Outcome.ERROR
    return Outcome.EMPTY if body == _EMPTY_RESULT else Outcome.ROWS


def parse(record: dict[str, Any]) -> Parsed:
    """Splits a record's transcript and checks it against the record's counts.

    Raises:
        ValueError: If the split disagrees with the recorded turns, tool calls or
            SQL errors.
    """
    turns, observations = split_transcript(record["transcript"])
    queries, invalid = [], 0
    for number, (turn, observation) in enumerate(zip(turns, observations), start=1):
        body = _OBSERVATION_BODY.match(observation).group(1)
        if body.startswith(_INVALID_ACTION):
            invalid += 1
            continue
        sql = _SQL_BLOCK.search(turn).group(1)  # the env runs the first block
        outcome = classify(body)
        queries.append(
            Query(number, sql, outcome, body.startswith("SQL Timeout"), body)
        )
    errors = sum(q.outcome is Outcome.ERROR for q in queries)
    if (len(turns), len(observations), errors) != (
        record["turns"],
        record["tool_calls"],
        record["sql_errors"],
    ):
        raise ValueError(f"{record['example_id']}: split disagrees with the record")
    return Parsed(
        record["example_id"],
        bool(record["answer_correct"]),
        record["final_sql"],
        queries,
        invalid,
    )


def load(run_dir: Path) -> dict[str, tuple[dict[str, Any], Parsed]]:
    with (run_dir / "episodes.jsonl").open() as file:
        records = [json.loads(line) for line in file]
    return {r["example_id"]: (r, parse(r)) for r in records}


def reproduce(name: str, run: dict[str, tuple[dict[str, Any], Parsed]]) -> dict:
    """The docs/results.md headline of one run, and whether it matches."""
    records = [r for r, _ in run.values()]
    found = {
        "questions": len(records),
        "answer_correct": sum(r["answer_correct"] for r in records) / len(records),
        "at_least_one_query": sum(r["tool_calls"] > 0 for r in records) / len(records),
        "minus_one": sum(r["reward"] == -1.0 for r in records),
    }
    correct, queried, minus_one = EXPECTED[name]
    found["matches_docs"] = (
        found["questions"] == QUESTIONS
        and round(found["answer_correct"], 3) == correct
        and round(found["at_least_one_query"], 3) == queried
        and found["minus_one"] == minus_one
    )
    return found


# Per-question indicators. Each returns None when the question is outside the
# measure's denominator, else True/False.


def _first(episode: Parsed, outcome: Outcome) -> int | None:
    return next(
        (i for i, q in enumerate(episode.queries) if q.outcome is outcome), None
    )


def had(outcome: Outcome):
    return lambda e: _first(e, outcome) is not None


def next_query_ok_after_error(e: Parsed) -> bool | None:
    i = _first(e, Outcome.ERROR)
    if i is None:
        return None
    later = e.queries[i + 1 :]
    return bool(later) and later[0].outcome is not Outcome.ERROR


def given(outcome: Outcome, test):
    return lambda e: None if _first(e, outcome) is None else test(e)


def queried_again_after_empty(e: Parsed) -> bool | None:
    i = _first(e, Outcome.EMPTY)
    return None if i is None else i + 1 < len(e.queries)


def final_source(e: Parsed) -> str | None:
    """Where the final SQL came from: tested_rows, tested_no_rows, never_run."""
    if e.final_sql is None:
        return None
    final = normalize(e.final_sql)
    outcomes = {q.outcome for q in e.queries if normalize(q.sql) == final}
    if Outcome.ROWS in outcomes:
        return "tested_rows"
    return "tested_no_rows" if outcomes else "never_run"


def final_outcome(e: Parsed) -> str | None:
    """The final SQL's own result when the episode shows it, else 'unknown'."""
    if e.final_sql is None:
        return None
    final = normalize(e.final_sql)
    matched = [q.outcome for q in e.queries if normalize(q.sql) == final]
    return matched[-1].value if matched else "unknown"


def bucket(e: Parsed) -> str:
    return "3+" if len(e.queries) >= 3 else str(len(e.queries))


def is_value(func, value):
    def test(e: Parsed) -> bool | None:
        found = func(e)
        return None if found is None else found == value

    return test


def correct_if(condition):
    return lambda e: e.correct if condition(e) else None


MEASURES: list[tuple[str, str, Any]] = [
    ("1", "Episodes with an SQL error in exploring", had(Outcome.ERROR)),
    ("1", "  of those: next query runs without error", next_query_ok_after_error),
    ("1", "  of those: end correct", given(Outcome.ERROR, lambda e: e.correct)),
    ("2", "Episodes with a zero-row exploring query", had(Outcome.EMPTY)),
    ("2", "  of those: run another query afterwards", queried_again_after_empty),
    ("2", "  of those: end correct", given(Outcome.EMPTY, lambda e: e.correct)),
    *[
        ("3", f"Final SQL {label} (of answers)", is_value(final_source, key))
        for key, label in [
            ("tested_rows", "= a query that returned rows"),
            ("tested_no_rows", "= a query that returned 0 rows or an error only"),
            ("never_run", "never run before"),
        ]
    ],
    *[
        ("3", f"  accuracy: {key}", correct_if(lambda e, k=key: final_source(e) == k))
        for key in ("tested_rows", "tested_no_rows", "never_run")
    ],
    *[
        ("4", f"Exploring queries = {b}", lambda e, b=b: bucket(e) == b)
        for b in ("0", "1", "2", "3+")
    ],
    *[
        ("4", f"  accuracy: {b} queries", correct_if(lambda e, b=b: bucket(e) == b))
        for b in ("0", "1", "2", "3+")
    ],
    *[
        ("5", f"Final SQL {label} (of answers)", is_value(final_outcome, key))
        for key, label in [
            ("error", "known to error"),
            ("empty", "known to return 0 rows"),
            ("rows", "known to return rows"),
            ("unknown", "result not in the episode (never run)"),
        ]
    ],
]


def indicators(run: dict[str, tuple[dict, Parsed]], test) -> dict[str, bool]:
    values = {q: test(p) for q, (_, p) in run.items()}
    return {q: bool(v) for q, v in values.items() if v is not None}


def change(base: dict[str, bool], other: dict[str, bool]) -> tuple[float, float, str]:
    """Difference other - base, its SE, and whether it was paired."""
    p0, p1 = _share(base), _share(other)
    if base.keys() == other.keys() and len(base) == QUESTIONS:
        diffs = [int(other[q]) - int(base[q]) for q in base]
        mean = sum(diffs) / len(diffs)
        var = sum((d - mean) ** 2 for d in diffs) / (len(diffs) - 1)
        return mean, math.sqrt(var / len(diffs)), "paired"
    se = math.sqrt(p0 * (1 - p0) / len(base) + p1 * (1 - p1) / len(other))
    return p1 - p0, se, "two-proportion"


def _share(values: dict[str, bool]) -> float:
    return sum(values.values()) / len(values) if values else float("nan")


def table(runs: dict[str, dict[str, tuple[dict, Parsed]]]) -> list[dict[str, Any]]:
    rows = []
    for group, label, test in MEASURES:
        found = {name: indicators(run, test) for name, run in runs.items()}
        row = {"behaviour": group, "measure": label.strip()}
        for name, values in found.items():
            row[name] = {"count": sum(values.values()), "of": len(values)}
        diff, se, kind = change(found["base"], found["saved"])
        diff42, se42, _ = change(found["base"], found["seed42"])
        row |= {
            "change": diff,
            "se": se,
            "se_kind": kind,
            "seed42_change": diff42,
            "seed42_se": se42,
            "over_2se": abs(diff) > 2 * se,
            "seed42_same_sign": diff * diff42 > 0,
        }
        row["trained_in"] = row["over_2se"] and row["seed42_same_sign"]
        rows.append(row)
    return rows


def _pct(cell: dict[str, int]) -> str:
    if not cell["of"]:
        return "– (0/0)"
    return f"{cell['count'] / cell['of']:.1%} ({cell['count']:,}/{cell['of']:,})"


def markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        (
            "| # | Measure | Base | Saved (seed 9) | Seed 42 | Change, pts (SE) |"
            " Seed 42 change (SE) | Trained in? |"
        ),
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        verdict = "**yes**" if r["trained_in"] else "no"
        if r["over_2se"] and not r["seed42_same_sign"]:
            verdict = "no (seed 42 disagrees)"
        lines.append(
            f"| {r['behaviour']} | {r['measure']} | {_pct(r['base'])} |"
            f" {_pct(r['saved'])} | {_pct(r['seed42'])} |"
            f" {100 * r['change']:+.1f} ({100 * r['se']:.1f}"
            f"{', paired' if r['se_kind'] == 'paired' else ''}) |"
            f" {100 * r['seed42_change']:+.1f} ({100 * r['seed42_se']:.1f}) |"
            f" {verdict} |"
        )
    return "\n".join(lines)


def extra_counts(run: dict[str, tuple[dict, Parsed]]) -> dict[str, int]:
    parsed = [p for _, p in run.values()]
    queries = [q for p in parsed for q in p.queries]
    return {
        "exploring_queries": len(queries),
        "rows": sum(q.outcome is Outcome.ROWS for q in queries),
        "empty": sum(q.outcome is Outcome.EMPTY for q in queries),
        "errors": sum(q.outcome is Outcome.ERROR for q in queries),
        "timeouts": sum(q.timeout for q in queries),
        "invalid_actions": sum(p.invalid_actions for p in parsed),
        "no_final_sql": sum(p.final_sql is None for p in parsed),
    }


def switched_to_tested(runs: dict[str, dict[str, tuple[dict, Parsed]]]) -> dict:
    """Questions the base model answered with never-run SQL, by the saved model's source.

    Accuracy of both models on the same questions, to see whether answering with a
    tested query goes with being right on questions the base model did not test.
    """
    found: dict[str, dict[str, int]] = {}
    for question, (_, base) in runs["base"].items():
        if final_source(base) != "never_run":
            continue
        saved = runs["saved"][question][1]
        cell = found.setdefault(
            final_source(saved) or "no_answer", {"n": 0, "base": 0, "saved": 0}
        )
        cell["n"] += 1
        cell["base"] += base.correct
        cell["saved"] += saved.correct
    return found


def _trim(text: str, limit: int) -> str:
    text = re.sub(r", db file: [^\n]*?\.sqlite", "", text)
    return text if len(text) <= limit else text[:limit] + " [...]"


def render(title: str, episode: Parsed) -> str:
    lines = [f"**{title}** (`{episode.example_id}`, correct: {episode.correct})", ""]
    lines.append("```")
    for q in episode.queries:
        lines.append(f"turn {q.turn} <sql>{_trim(' '.join(q.sql.split()), 400)}</sql>")
        lines.append(f"  -> {q.outcome.value}: {_trim(q.observation, 240)}")
    final = (
        "(none)" if episode.final_sql is None else " ".join(episode.final_sql.split())
    )
    lines += [f"final <solution>{_trim(final, 400)}</solution>", "```", ""]
    return "\n".join(lines)


def _shortest(run: dict[str, tuple[dict, Parsed]], keep) -> Parsed:
    picks = [(len(r["transcript"]), p) for r, p in run.values() if keep(p)]
    return min(picks, key=lambda pick: pick[0])[1]


def examples(runs: dict[str, dict[str, tuple[dict, Parsed]]]) -> str:
    """The shortest saved-model episode for behaviours 1 and 2, and a flip."""
    saved, base = runs["saved"], runs["base"]
    fixed = _shortest(saved, lambda p: next_query_ok_after_error(p) and p.correct)
    retried = _shortest(saved, lambda p: queried_again_after_empty(p) and p.correct)
    flip = _shortest(
        saved,
        lambda p: (
            p.correct
            and final_source(p) == "tested_rows"
            and not base[p.example_id][1].correct
            and final_source(base[p.example_id][1]) == "never_run"
            # A -1 here is a <solution> tag quoted in the base model's thinking,
            # which makes the recorded final_sql junk: not a different behaviour.
            and base[p.example_id][0]["reward"] != -1.0
        ),
    )
    return "\n".join(
        [
            render("1. Saved model fixes an SQL error", fixed),
            render("2. Saved model retries after zero rows", retried),
            render("3a. Base model, wrong", base[flip.example_id][1]),
            render("3b. Saved model, right", flip),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", nargs=3, help="base=DIR saved=DIR seed42=DIR")
    args = parser.parse_args()
    dirs = dict(item.split("=", 1) for item in args.runs)
    runs = {name: load(Path(path)) for name, path in dirs.items()}

    checks = {name: reproduce(name, run) for name, run in runs.items()}
    if not all(c["matches_docs"] for c in checks.values()):
        json.dump(checks, sys.stderr, indent=2)
        sys.exit("a run does not reproduce its docs/results.md headline")

    rows = table(runs)
    args.out.mkdir(parents=True, exist_ok=True)
    result = {
        "runs": dirs,
        "reproduction": checks,
        "counts": {name: extra_counts(run) for name, run in runs.items()},
        "measures": rows,
        "base_never_run_by_saved_source": switched_to_tested(runs),
    }
    (args.out / "behaviours.json").write_text(json.dumps(result, indent=2))
    (args.out / "behaviours.md").write_text(markdown(rows) + "\n")
    (args.out / "examples.md").write_text(examples(runs))
    print(markdown(rows))
    print(
        json.dumps({k: result[k] for k in ("counts", "base_never_run_by_saved_source")})
    )


if __name__ == "__main__":
    main()
