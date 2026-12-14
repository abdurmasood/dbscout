"""Scores a final answer's rows against the correct SQL's rows.

Rows are compared as skyrl-gym compares them: as frozensets of row tuples, so row
order and duplicate rows are ignored and values compare with Python's ==
(1 == 1.0, None == None, '1' != 1). An exact match scores 1.0. Anything else that
shares rows with the correct result scores a near miss in (0, 0.5]:

    near miss = 0.5 * F1 * matched columns / max(answer columns, correct columns)

F1 is over distinct rows, after both results are cut down to the column pairs that
align_columns matches, so a reordered or extra column still lets the rows match,
while extra and missing rows and columns all lower the score. docs/gym-v1.md says
why this formula.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

Row = tuple[Any, ...]

EXACT_SCORE = 1.0
NEAR_MISS_CEILING = 0.5
WRONG_SCORE = 0.0
FORMAT_SCORE = -1.0


class Outcome(StrEnum):
    """What a finished episode's answer amounted to."""

    EXACT = "exact"  # same rows as the correct SQL
    NEAR_MISS = "near_miss"  # shares rows with it, after aligning columns
    WRONG_ROWS = "wrong_rows"  # valid SQL, rows, none of them right
    NO_ROWS = "no_rows"  # valid SQL that returns no rows
    SQL_ERROR = "sql_error"  # the answer fails or passes the 30 s limit
    GOLD_ERROR = "gold_error"  # the correct SQL fails; nothing to compare with
    BAD_FORMAT = "bad_format"  # a <solution> block that breaks the tag rules
    NO_ANSWER = "no_answer"  # no <solution> before the turns ran out


@dataclass(frozen=True)
class Score:
    """A finished episode's outcome and reward, before any waste penalty."""

    outcome: Outcome
    value: float


def score_rows(answer: frozenset[Row] | None, correct: frozenset[Row] | None) -> Score:
    """Scores a well-formed answer's result against the correct result.

    Args:
        answer: The answer SQL's distinct rows, or None if it failed or timed out.
        correct: The correct SQL's distinct rows, or None if it failed or timed out.

    Returns:
        The outcome and its score, from 0.0 to 1.0.
    """
    if correct is None:
        return Score(Outcome.GOLD_ERROR, WRONG_SCORE)
    if answer is None:
        return Score(Outcome.SQL_ERROR, WRONG_SCORE)
    # First, as in skyrl-gym: when the correct result is empty, an empty answer is
    # exact. The training sets drop such questions (SkyRL issue #2451).
    if answer == correct:
        return Score(Outcome.EXACT, EXACT_SCORE)
    if not answer:
        return Score(Outcome.NO_ROWS, WRONG_SCORE)
    partial = near_miss(answer, correct)
    if partial == 0.0:
        return Score(Outcome.WRONG_ROWS, WRONG_SCORE)
    return Score(Outcome.NEAR_MISS, partial)


def near_miss(answer: frozenset[Row], correct: frozenset[Row]) -> float:
    """Partial credit for a wrong answer that shares rows with the correct one.

    Args:
        answer: The answer's distinct rows; not equal to correct.
        correct: The correct distinct rows.

    Returns:
        0.0 when no row matches on the aligned columns, else a score in (0, 0.5].
    """
    if not answer or not correct:
        return 0.0
    answer_width, correct_width = _width(answer), _width(correct)
    pairs = align_columns(answer, correct)
    if not pairs:
        return 0.0
    correct_columns = [correct_column for correct_column, _ in pairs]
    answer_columns = [answer_column for _, answer_column in pairs]
    f1 = _row_f1(_project(answer, answer_columns), _project(correct, correct_columns))
    column_share = len(pairs) / max(answer_width, correct_width)
    return NEAR_MISS_CEILING * f1 * column_share


def align_columns(
    answer: frozenset[Row], correct: frozenset[Row]
) -> list[tuple[int, int]]:
    """Pairs each correct column with at most one answer column holding its values.

    Greedy on the Jaccard overlap of each column pair's distinct non-NULL values,
    highest first; ties go to the pair whose positions are closest, then to the
    leftmost. A pair with no shared value is never matched. One pass over the rows
    per column, so very large results stay linear.

    Args:
        answer: The answer's distinct rows, all of one width.
        correct: The correct distinct rows, all of one width.

    Returns:
        (correct column, answer column) pairs, in correct-column order.
    """
    answer_values = _column_values(answer)
    correct_values = _column_values(correct)
    candidates = []
    for correct_column, wanted in enumerate(correct_values):
        for answer_column, given in enumerate(answer_values):
            shared = len(wanted & given)
            if shared:
                jaccard = shared / len(wanted | given)
                distance = abs(correct_column - answer_column)
                candidates.append((-jaccard, distance, correct_column, answer_column))
    pairs, used_correct, used_answer = [], set(), set()
    for _, _, correct_column, answer_column in sorted(candidates):
        if correct_column not in used_correct and answer_column not in used_answer:
            pairs.append((correct_column, answer_column))
            used_correct.add(correct_column)
            used_answer.add(answer_column)
    return sorted(pairs)


def _width(rows: frozenset[Row]) -> int:
    return len(next(iter(rows)))


def _column_values(rows: frozenset[Row]) -> list[set[Any]]:
    # NULL says nothing about which column is which, so it never aligns columns.
    columns: list[set[Any]] = [set() for _ in range(_width(rows))]
    for row in rows:
        for column, value in zip(columns, row, strict=True):
            if value is not None:
                column.add(value)
    return columns


def _project(rows: Iterable[Row], columns: Sequence[int]) -> set[Row]:
    return {tuple(row[column] for column in columns) for row in rows}


def _row_f1(answer: set[Row], correct: set[Row]) -> float:
    shared = len(answer & correct)
    if shared == 0:
        return 0.0
    precision, recall = shared / len(answer), shared / len(correct)
    return 2 * precision * recall / (precision + recall)
