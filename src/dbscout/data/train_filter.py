"""Which SkyRL-SQL-653 training questions to drop before training (SkyRL issue #2451).

SkyRL's reward compares result sets, so when a question's correct SQL returns no
rows, any query that returns no rows scores 1.0. Questions whose correct SQL reads
the current date drift: their correct result changes with the day the run happens.
Both kinds are dropped.

The decision is made once and committed as a list of dropped row indices
(skyrl_sql_653_dropped.json), so the training set does not change with the date.
This module is pure: no SQL, no parquet. It runs both in dbscout's environment and,
imported by path, in SkyRL's venv on the pod.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

DROPPED_LIST = Path(__file__).parent / "skyrl_sql_653_dropped.json"

# SQLite reads the clock through 'now', the CURRENT_* keywords, and the date and
# time functions called with no time value (date() means date('now')).
_DATE_DEPENDENT = re.compile(
    r"""['"]now['"]"""
    r"|\bcurrent_(?:date|time|timestamp)\b"
    r"|\b(?:date|time|datetime|julianday|unixepoch)\s*\(\s*\)"
    r"|\bstrftime\s*\(\s*'[^']*'\s*\)",
    re.IGNORECASE,
)


class DropReason(StrEnum):
    """Why a training question is left out."""

    # Checked first: whether such a question's result is empty depends on the day.
    DATE_DEPENDENT = "date_dependent"
    EMPTY_RESULT = "empty_result"
    # Only BIRD train's list uses these (bird_train.bird_drop_reason). SkyRL's 653
    # rows all run, so drop_reason raises on a failed correct SQL instead.
    GOLD_ERROR = "gold_error"
    GOLD_TIMEOUT = "gold_timeout"


class DroppedListError(ValueError):
    """The committed dropped list does not fit the training file it is applied to."""


def is_date_dependent(sql: str) -> bool:
    """Whether sql's result depends on the day it runs."""
    return _DATE_DEPENDENT.search(sql) is not None


def drop_reason(gold_sql: str, gold_rows: frozenset | None) -> DropReason | None:
    """Decides whether one training question stays.

    Args:
        gold_sql: The question's correct SQL.
        gold_rows: Its result as SkyRL's grader computes it (a frozenset of rows),
            or None if it failed to run.

    Returns:
        Why to drop the question, or None to keep it.

    Raises:
        ValueError: If gold_rows is None. A correct SQL that fails to run is a
            broken question, and SkyRL would score every answer to it 0.
    """
    if is_date_dependent(gold_sql):
        return DropReason.DATE_DEPENDENT
    if gold_rows is None:
        raise ValueError(f"correct SQL failed to run: {gold_sql[:200]!r}")
    if not gold_rows:
        return DropReason.EMPTY_RESULT
    return None


@dataclass(frozen=True)
class DroppedQuestion:
    """One dropped row of train.parquet.

    Attributes:
        index: Row position in train.parquet.
        db_id: The row's database, kept as a check that the list fits the file.
        reason: Why it is dropped.
    """

    index: int
    db_id: str
    reason: DropReason


@dataclass(frozen=True)
class DroppedList:
    """The committed decision: which rows of one exact train.parquet to drop.

    Attributes:
        train_sha256: SHA-256 of the train.parquet the decision was made on.
        train_rows: Its row count.
        dropped: The dropped rows, by index.
    """

    train_sha256: str
    train_rows: int
    dropped: tuple[DroppedQuestion, ...]

    @property
    def expected_kept(self) -> int:
        return self.train_rows - len(self.dropped)

    def to_json(self, provenance: dict[str, Any]) -> str:
        """Serializes the list, with provenance notes for readers.

        One dropped row per line, so a diff of the file reads row by row.
        """
        header = json.dumps(
            {
                **provenance,
                "train_sha256": self.train_sha256,
                "train_rows": self.train_rows,
            },
            indent=1,
        )
        rows = ",\n".join(
            "  "
            + json.dumps({"index": d.index, "db_id": d.db_id, "reason": d.reason.value})
            for d in self.dropped
        )
        return f'{header[:-2]},\n "dropped": [\n{rows}\n ]\n}}\n'

    @classmethod
    def from_json(cls, text: str) -> "DroppedList":
        raw = json.loads(text)
        return cls(
            train_sha256=raw["train_sha256"],
            train_rows=raw["train_rows"],
            dropped=tuple(
                DroppedQuestion(d["index"], d["db_id"], DropReason(d["reason"]))
                for d in raw["dropped"]
            ),
        )


def kept_indices(
    dropped: DroppedList, train_sha256: str, db_ids: Sequence[str]
) -> list[int]:
    """Row indices of train.parquet to keep, after checking the list fits the file.

    Args:
        dropped: The committed decision.
        train_sha256: SHA-256 of the train.parquet being filtered.
        db_ids: Its db_id column, in row order.

    Returns:
        The kept row indices in their original order.

    Raises:
        DroppedListError: If the file is not the one the decision was made on, an
            index is out of range or repeated, a row's db_id does not match, or the
            kept count is not train_rows minus the dropped count.
    """
    if train_sha256 != dropped.train_sha256:
        raise DroppedListError(
            f"train.parquet has SHA-256 {train_sha256}, but the dropped list was "
            f"decided on {dropped.train_sha256}"
        )
    if len(db_ids) != dropped.train_rows:
        raise DroppedListError(
            f"train.parquet has {len(db_ids)} rows, the dropped list expects "
            f"{dropped.train_rows}"
        )
    seen: set[int] = set()
    for question in dropped.dropped:
        if not 0 <= question.index < len(db_ids):
            raise DroppedListError(f"dropped index {question.index} is out of range")
        if question.index in seen:
            raise DroppedListError(f"dropped index {question.index} is listed twice")
        if db_ids[question.index] != question.db_id:
            raise DroppedListError(
                f"row {question.index} has db_id {db_ids[question.index]!r}, "
                f"the dropped list says {question.db_id!r}"
            )
        seen.add(question.index)
    kept = [index for index in range(len(db_ids)) if index not in seen]
    if len(kept) != dropped.expected_kept:
        raise DroppedListError(
            f"kept {len(kept)} rows, expected {dropped.expected_kept}"
        )
    return kept
