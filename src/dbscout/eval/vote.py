"""Majority vote over several tries at one question.

Tries vote with the rows their final SQL returns, compared the way SkyRL grades an
answer: as a set of row tuples, so row order is ignored and column order is not.
"""

from collections.abc import Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Vote:
    """The outcome of one question's vote.

    Attributes:
        winner: Index of the earliest try in the winning group, or None when no try
            returned rows.
        top_votes: Tries in the winning group (0 when no try voted).
        tied: Another group had as many tries as the winning one.
    """

    winner: int | None
    top_votes: int
    tied: bool


def majority_vote(results: Sequence[Hashable | None]) -> Vote:
    """Picks the result most tries agree on.

    Args:
        results: Each try's rows, in try order; None for a try that errored or gave
            no answer, which does not vote.

    Returns:
        The biggest group of equal results. On a tie, the group holding the
        earliest try wins.
    """
    first_try: dict[Hashable, int] = {}
    votes: dict[Hashable, int] = {}
    for index, rows in enumerate(results):
        if rows is None:
            continue
        first_try.setdefault(rows, index)
        votes[rows] = votes.get(rows, 0) + 1
    if not votes:
        return Vote(winner=None, top_votes=0, tied=False)
    top_votes = max(votes.values())
    leaders = [rows for rows, count in votes.items() if count == top_votes]
    winner = min(first_try[rows] for rows in leaders)
    return Vote(winner=winner, top_votes=top_votes, tied=len(leaders) > 1)
