"""Compares rules for picking one answer among several tries, on pick_features.py output.

A rule (dbscout.eval.pick) sees only what is known without the correct answer: each
try's rows, as fingerprints, and how its episode went. gold_correct is read only to
score the pick. The first rule is the plain vote (dbscout.eval.vote.majority_vote):
tries vote with their exact rows, errors and no-answers don't vote, the biggest group
wins and a tie goes to the group with the earliest try.

Questions are split by database into a design part and a held-out part, so a rule
chosen on the design part can be checked on databases it has not seen.

    uv run python scripts/eval/pick_rules.py FEATURES OUTPUT --max-turns 6 \\
        [--holdout 0.3 --seed 0]
"""

import argparse
import json
import random
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pick_features import fingerprint

from dbscout.eval.pick import (
    FROZEN_BACKUP,
    FROZEN_MAIN,
    PLAIN_VOTE,
    Grouping,
    Rule,
    TieBreak,
    TryFacts,
    pick,
)

LENGTH_LIMIT_TOKENS = 2950
NULL_ROW = fingerprint(frozenset({(None,)}))


def run_first_weight(facts: TryFacts) -> float:
    return 1.0 if facts.run_first else 0.5


def limit_weight(facts: TryFacts) -> float:
    return 0.5 if facts.hit_limit else 1.0


def run_first_and_limit_weight(facts: TryFacts) -> float:
    return run_first_weight(facts) * limit_weight(facts)


def error_weight(facts: TryFacts) -> float:
    return 1.0 / (1.0 + facts.sql_errors)


GOOD_TIES = (TieBreak.RUN_FIRST, TieBreak.NO_LIMIT, TieBreak.FEWER_TURNS)
ROUNDED = Grouping.LOOSE_ROUNDED

RULES = [
    PLAIN_VOTE,
    Rule("1 empty doesn't vote", drop_empty=True),
    Rule("1b empty or a lone NULL row doesn't vote", drop_empty=True, drop_null=True),
    Rule("2a loose groups", grouping=Grouping.LOOSE),
    Rule("2b loose groups, floats rounded", grouping=ROUNDED),
    Rule("3a tie: run first", tiebreak=(TieBreak.RUN_FIRST,)),
    Rule("3b tie: fewer turns", tiebreak=(TieBreak.FEWER_TURNS,)),
    Rule("3c tie: no limit hit", tiebreak=(TieBreak.NO_LIMIT,)),
    Rule("3d tie: run first, no limit, fewer turns", tiebreak=GOOD_TIES),
    Rule("3e tie: fewer columns", tiebreak=(TieBreak.FEWER_COLUMNS,)),
    Rule("3f tie: fewer SQL errors", tiebreak=(TieBreak.FEWER_SQL_ERRORS,)),
    Rule("4a weight: run first 1, else 0.5", weight=run_first_weight),
    Rule("4b weight: limit hit 0.5", weight=limit_weight),
    Rule("4c weight: 4a x 4b", weight=run_first_and_limit_weight),
    Rule("4d weight: 1/(1+SQL errors)", weight=error_weight),
    Rule("5a 1+2b", grouping=ROUNDED, drop_empty=True),
    Rule("5b 1+3d", drop_empty=True, tiebreak=GOOD_TIES),
    Rule("5c 2b+3d", grouping=ROUNDED, tiebreak=GOOD_TIES),
    Rule("5d 1+2b+3d", grouping=ROUNDED, drop_empty=True, tiebreak=GOOD_TIES),
    Rule(
        "5e 1+2b+3d+fewer columns",
        grouping=ROUNDED,
        drop_empty=True,
        tiebreak=(*GOOD_TIES, TieBreak.FEWER_COLUMNS),
    ),
    Rule(
        "5h 1b+2b+3d+fewer columns",
        grouping=ROUNDED,
        drop_empty=True,
        drop_null=True,
        tiebreak=(*GOOD_TIES, TieBreak.FEWER_COLUMNS),
    ),
    Rule("5f 1+2b+4a", grouping=ROUNDED, drop_empty=True, weight=run_first_weight),
    Rule(
        "5g 1+2b+4a+3d",
        grouping=ROUNDED,
        drop_empty=True,
        weight=run_first_weight,
        tiebreak=GOOD_TIES,
    ),
]


def try_facts(t: dict[str, Any], max_turns: int) -> TryFacts:
    """The gold-free facts of one feature record."""
    found = t["status"] == "rows"
    return TryFacts(
        exact=t["exact"],
        loose=t["loose"],
        loose_rounded=t["loose_round"],
        n_rows=t["n_rows"] if found else 0,
        n_cols=t["n_cols"] if found else 0,
        null_only=t["exact"] == NULL_ROW,
        run_first=t["run_first"],
        turns=t["turns"],
        hit_limit=(
            t["turns"] >= max_turns or t["max_turn_tokens"] >= LENGTH_LIMIT_TOKENS
        ),
        sql_errors=t["sql_errors"],
    )


def load_questions(features: Path, max_turns: int) -> list[dict[str, Any]]:
    """Questions as {db_id, facts, correct}; correct is for scoring only."""
    with features.open() as file:
        rows = [json.loads(line) for line in file]
    return [
        {
            "question": row["question"],
            "db_id": row["db_id"],
            "facts": [try_facts(t, max_turns) for t in row["tries"]],
            "correct": [t["gold_correct"] for t in row["tries"]],
        }
        for row in rows
    ]


def split_by_database(
    questions: list[dict[str, Any]], holdout: float, seed: int
) -> tuple[set[str], set[str]]:
    """Seeded database split into (design, held-out) database ids."""
    databases = sorted({q["db_id"] for q in questions})
    random.Random(seed).shuffle(databases)
    cut = round(len(databases) * holdout)
    return set(databases[cut:]), set(databases[:cut])


def paired(rule_correct: list[bool], base_correct: list[bool]) -> dict[str, float]:
    """Paired change vs the base in points, its SE, and flips each way."""
    n = len(rule_correct)
    diffs = [float(a) - float(b) for a, b in zip(rule_correct, base_correct)]
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    return {
        "change": 100 * mean,
        "se": 100 * (var / n) ** 0.5,
        "gained": sum(d > 0 for d in diffs),
        "lost": sum(d < 0 for d in diffs),
    }


def correct_under(rule: Rule, questions: list[dict[str, Any]]) -> list[bool]:
    """Whether the rule's pick is right, per question."""
    picks = (pick(rule, q["facts"]) for q in questions)
    return [i is not None and q["correct"][i] for i, q in zip(picks, questions)]


def evaluate(rules: Sequence[Rule], questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy and paired change vs the plain vote for every rule on these questions."""
    n = len(questions)
    base = correct_under(rules[0], questions)
    single = sum(sum(q["correct"]) / len(q["correct"]) for q in questions)
    best = sum(any(q["correct"]) for q in questions)
    out: dict[str, Any] = {
        "questions": n,
        "single_try": 100 * single / n,
        "best_of_n": 100 * best / n,
        "rules": {},
    }
    for rule in rules:
        correct = correct_under(rule, questions)
        out["rules"][rule.name] = {"accuracy": 100 * sum(correct) / n} | paired(
            correct, base
        )
    return out


def table(parts: dict[str, dict[str, Any]]) -> str:
    """Markdown table: one row per rule, accuracy and change (SE) for each part."""
    names = list(parts)
    head = "| Rule | " + " | ".join(
        f"{p} acc | {p} change (SE) | {p} +/−" for p in names
    )
    lines = [head + " |", "|---" + "|---:" * (3 * len(names)) + "|"]
    for label, key in (("single try", "single_try"), ("best of n", "best_of_n")):
        cells = " | ".join(f"{parts[p][key]:.2f} | | " for p in names)
        lines.append(f"| {label} | {cells} |")
    for rule in parts[names[0]]["rules"]:
        cells = []
        for p in names:
            r = parts[p]["rules"][rule]
            cells.append(
                f"{r['accuracy']:.2f} | {r['change']:+.2f} ({r['se']:.2f}) | "
                f"+{r['gained']}/−{r['lost']}"
            )
        lines.append(f"| {rule} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("features", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--max-turns",
        type=int,
        required=True,
        help="the episodes' turn limit (6 for the train screen, 5 for BIRD dev)",
    )
    parser.add_argument(
        "--frozen",
        action="store_true",
        help="score only the plain vote and the frozen rules, on every question",
    )
    parser.add_argument("--holdout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    questions = load_questions(args.features, args.max_turns)
    summary: dict[str, Any] = {"features": str(args.features)}
    if args.frozen:
        parts = {"all": evaluate([PLAIN_VOTE, FROZEN_MAIN, FROZEN_BACKUP], questions)}
    else:
        design_dbs, held_dbs = split_by_database(questions, args.holdout, args.seed)
        parts = {
            "all": evaluate(RULES, questions),
            "design": evaluate(
                RULES, [q for q in questions if q["db_id"] in design_dbs]
            ),
            "held-out": evaluate(
                RULES, [q for q in questions if q["db_id"] in held_dbs]
            ),
        }
        summary |= {
            "holdout": args.holdout,
            "seed": args.seed,
            "held_out_databases": sorted(held_dbs),
        }
    summary["parts"] = parts
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "rules.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "rules.md").write_text(table(parts) + "\n")
    print(table(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
