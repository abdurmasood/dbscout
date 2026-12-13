"""The one question format every data source loads into."""

from dataclasses import dataclass
from enum import StrEnum
from typing import TypedDict


class DataSource(StrEnum):
    """Where a question comes from. The values are SkyRL's `data` field values."""

    SYNSQL = "synsql"
    SPIDER = "spider"
    BIRD = "bird"


class Message(TypedDict):
    role: str
    content: str


@dataclass(frozen=True)
class Example:
    """One question about one database, with the SQL whose results count as correct.

    Attributes:
        id: Unique within its dataset.
        db_id: The database's folder and file name in SkyRL's layout.
        data_source: Picks the folder SkyRL looks in for the database.
        question: The natural-language question.
        gold_sql: Correct SQL; the agent's answer must return the same results.
        prompt: The chat messages the model starts from, in SkyRL's prompt format.
        evidence: BIRD's human-written hint, if any.
        difficulty: BIRD's difficulty label, if any.
    """

    id: str
    db_id: str
    data_source: DataSource
    question: str
    gold_sql: str
    prompt: tuple[Message, ...]
    evidence: str | None = None
    difficulty: str | None = None
