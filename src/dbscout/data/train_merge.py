"""Merges training question sets from different sources into one training file.

Option B of runs/heldout-db-plan-20261215/plan.md trains on BIRD train's questions
plus the Spider train questions the screen kept. Each source numbers its questions
from 0 (`extra_info.index`), so a question is identified by (data, index), never by
the index alone. Pure: rows in, rows out; the parquet handling is in
scripts/train/merge_train_sets.py.
"""

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from dbscout.data.errors import DatasetFormatError

Row = Mapping[str, Any]


def question_key(row: Row) -> tuple[str, int]:
    """The (data, extra_info.index) pair that names a question across sources."""
    return row["data"], row["extra_info"]["index"]


def merge_training_rows(
    parts: Sequence[Sequence[Row]], forbidden_databases: Iterable[str]
) -> list[Row]:
    """Concatenates the parts, in order, after checking they can train together.

    Args:
        parts: Rows of each source file, all with the same columns.
        forbidden_databases: db_ids no training row may use (BIRD dev's databases
            and the held-out ones), compared by name whatever the row's data set.

    Returns:
        Every row of every part, part after part.

    Raises:
        DatasetFormatError: If the parts' columns differ, a (data, index) pair
            appears twice, or a row uses a forbidden database.
    """
    rows = [row for part in parts for row in part]
    columns = {tuple(sorted(row)) for row in rows}
    if len(columns) > 1:
        raise DatasetFormatError(f"the parts' columns differ: {sorted(columns)}")
    seen: set[tuple[str, int]] = set()
    for row in rows:
        key = question_key(row)
        if key in seen:
            raise DatasetFormatError(f"question {key} appears twice")
        seen.add(key)
    forbidden = set(forbidden_databases)
    used = sorted({row["db_id"] for row in rows} & forbidden)
    if used:
        raise DatasetFormatError(f"rows use forbidden databases: {used}")
    return rows
