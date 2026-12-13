"""Confirms a setup matches ours by scoring BIRD dev's correct SQL against itself.

If the databases, questions and grader are the same as ours, every question scores
1.0 except two whose correct SQL outruns SkyRL's grading timeout.
"""

import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from dbscout.data.example import Example
from dbscout.env.episode import Episode

EXPECTED_QUESTION_COUNT = 1_534

# Their correct SQL runs for over 60 s here, past SkyRL's 30 s grading timeout,
# so they score 0.0 (see docs/implementation-plan.md).
UNSCORABLE_IDS = frozenset({"bird-dev-518", "bird-dev-701"})


@dataclass(frozen=True)
class GoldScore:
    """The reward one question's correct SQL earns against itself.

    Attributes:
        example_id: e.g. "bird-dev-518".
        reward: 1.0 when the results match; 0.0 when the SQL failed or timed out.
        seconds: Wall-clock time to grade it.
    """

    example_id: str
    reward: float
    seconds: float


@dataclass(frozen=True)
class Verdict:
    """Whether the scores match ours, with lines to print.

    Attributes:
        passed: True when the setup matches.
        lines: A human-readable report, ending with PASS or FAIL.
    """

    passed: bool
    lines: tuple[str, ...]


def score_gold_sql(
    examples: Sequence[Example], db_root: Path, workers: int
) -> list[GoldScore]:
    """Grades each question's correct SQL as if the model had answered with it.

    Args:
        examples: BIRD dev questions.
        db_root: SkyRL database root holding their databases.
        workers: Questions graded at once. sqlite3 releases the GIL while a query
            runs, so threads run queries in parallel.

    Returns:
        One score per example, in input order.
    """
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda example: _score(example, db_root), examples))


def judge(scores: Sequence[GoldScore]) -> Verdict:
    """Compares scores with ours: 1.0 everywhere except UNSCORABLE_IDS.

    The two slow questions may still score 1.0 on a faster machine; that passes.
    """
    lines = []
    perfect = sum(1 for score in scores if score.reward == 1.0)
    lines.append(
        f"{perfect:,} of {len(scores):,} questions scored 1.0 "
        f"(expected {EXPECTED_QUESTION_COUNT - len(UNSCORABLE_IDS):,} "
        f"of {EXPECTED_QUESTION_COUNT:,})"
    )

    failures = []
    if len(scores) != EXPECTED_QUESTION_COUNT:
        failures.append(f"expected {EXPECTED_QUESTION_COUNT:,} questions")

    for score in scores:
        if score.example_id in UNSCORABLE_IDS:
            outcome = "expected: over the 30 s timeout, cannot be scored"
            if score.reward == 1.0:
                outcome = "scored even though it timed out for us; fine"
            lines.append(f"  {_describe(score)} ({outcome})")
        elif score.reward != 1.0:
            lines.append(f"  {_describe(score)} (unexpected)")
            failures.append(f"{score.example_id} scored {score.reward}")

    seen = {score.example_id for score in scores}
    if missing := sorted(UNSCORABLE_IDS - seen):
        failures.append(f"questions not found: {', '.join(missing)}")

    if failures:
        lines.append("FAIL: setup does not match the baseline: " + "; ".join(failures))
    else:
        lines.append("PASS: setup matches the baseline")
    return Verdict(passed=not failures, lines=tuple(lines))


def _score(example: Example, db_root: Path) -> GoldScore:
    start = time.monotonic()
    episode = Episode(example, db_root=db_root)
    episode.reset()
    answer = (
        f"<think>Use the correct SQL.</think><solution>{example.gold_sql}</solution>"
    )
    reward = episode.step(answer).reward
    return GoldScore(example.id, reward, time.monotonic() - start)


def _describe(score: GoldScore) -> str:
    return f"{score.example_id}: reward {score.reward} after {score.seconds:.1f} s"
