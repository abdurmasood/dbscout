"""Holds back whole databases: their questions check training, none of them train.

Run 7 held back 200 questions, but all 59 of their databases were training databases
too, while BIRD dev's 11 databases appear nowhere in BIRD train. Here every question
of a held-out database goes to the held-out set, so the check sees unseen databases,
as BIRD dev does.

No database may dominate the held-out set: only databases with a middling number of
questions are eligible (HeldoutRule.min_questions to max_questions), and the total is
capped. Pure: no files.
"""

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from dbscout.gym.repeat_split import SplitError


@dataclass(frozen=True)
class HeldoutRule:
    """How many databases to hold out, and which are eligible.

    Attributes:
        databases: How many databases to hold out.
        min_questions: A database needs at least this many questions to be eligible.
        max_questions: And at most this many, so no one database dominates.
        min_total: The held-out set must have at least this many questions.
        max_total: And at most this many.
    """

    databases: int = 10
    min_questions: int = 10
    max_questions: int = 40
    min_total: int = 200
    max_total: int = 300


@dataclass(frozen=True)
class DatabaseSplit:
    """Which databases are held out, and the row positions on each side.

    Attributes:
        heldout_databases: The held-out databases, in the order they were drawn.
        train: Positions of the rows of every other database, ascending.
        heldout: Positions of the held-out databases' rows, ascending.
    """

    heldout_databases: tuple[str, ...]
    train: tuple[int, ...]
    heldout: tuple[int, ...]


def pick_heldout_databases(
    db_ids: Sequence[str], rule: HeldoutRule, seed: int
) -> tuple[str, ...]:
    """Draws the held-out databases from one row's db_id per question.

    Shuffles the eligible databases (sorted first, so the order of db_ids does not
    matter) with random.Random(seed), then takes them in that order, skipping any
    that would push the total past rule.max_total, until rule.databases are taken.

    Raises:
        SplitError: If the eligible databases cannot give rule.databases databases
            with rule.min_total to rule.max_total questions.
    """
    counts = Counter(db_ids)
    eligible = sorted(
        db
        for db, count in counts.items()
        if rule.min_questions <= count <= rule.max_questions
    )
    random.Random(seed).shuffle(eligible)
    chosen: list[str] = []
    total = 0
    for db in eligible:
        if len(chosen) == rule.databases:
            break
        if total + counts[db] <= rule.max_total:
            chosen.append(db)
            total += counts[db]
    if len(chosen) < rule.databases or total < rule.min_total:
        raise SplitError(
            f"got {len(chosen)} databases with {total} questions from "
            f"{len(eligible)} eligible; wanted {rule.databases} with "
            f"{rule.min_total}-{rule.max_total}"
        )
    return tuple(chosen)


def split_by_database(
    db_ids: Sequence[str], rule: HeldoutRule, seed: int
) -> DatabaseSplit:
    """Splits rows so that no held-out database has a row on the training side."""
    heldout_databases = pick_heldout_databases(db_ids, rule, seed)
    held = set(heldout_databases)
    return DatabaseSplit(
        heldout_databases=heldout_databases,
        train=tuple(p for p, db in enumerate(db_ids) if db not in held),
        heldout=tuple(p for p, db in enumerate(db_ids) if db in held),
    )
