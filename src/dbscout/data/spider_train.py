"""Converts Spider train into SkyRL's training parquet rows, and finds leaky databases.

Spider's train_spider.json has the questions and correct SQL. OmniSQL's
train_spider.json (in data.zip, beside train_bird.json) has the same questions in the
same order, with the schema written the way SkyRL's prompts use it. The rows have the
columns of the BIRD training parquets, data="spider", and the same system prompt.

Spider databases that look like a BIRD dev database or a held-out BIRD database must
not train: by name (ignoring a trailing _<number>), or by shared table or column names.

Pure: no SQL, no parquet. scripts/train/build_spider_train.py does the rest.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dbscout.data.bird_train import omnisql_question
from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource
from dbscout.data.prompt import build_skyrl_prompt, extract_omnisql_schema

# The BIRD training parquets' values for every row.
_ENV_CLASS = "text2sql"
_REWARD_METHOD = "rule"
_SPLIT = "train"

# Two databases are "alike" at or above either share of shared names (Jaccard).
# Measured 2026-12-15 on Spider train against BIRD dev and the held-out databases:
# formula_1 shares all names, soccer_1 shares 6 of 8 tables (0.75) and 0.39 of
# columns; the next pair shares no table and 0.21 of columns (generic names).
TABLE_SHARE = 0.5
COLUMN_SHARE = 0.3


def build_spider_train_rows(
    spider_rows: Sequence[dict[str, Any]], omnisql_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Builds one training row per Spider train question, in file order.

    Args:
        spider_rows: Spider's train_spider.json.
        omnisql_rows: OmniSQL's train_spider.json.

    Returns:
        Rows with the BIRD training parquets' columns. extra_info.index is the
        question's position in Spider's train_spider.json.

    Raises:
        DatasetFormatError: If the files don't line up or a row is malformed.
    """
    if len(spider_rows) != len(omnisql_rows):
        raise DatasetFormatError(
            f"row counts differ: {len(spider_rows)} Spider rows, "
            f"{len(omnisql_rows)} OmniSQL rows"
        )
    return [
        _to_row(index, spider_row, omnisql_row)
        for index, (spider_row, omnisql_row) in enumerate(
            zip(spider_rows, omnisql_rows)
        )
    ]


def _to_row(
    index: int, spider_row: dict[str, Any], omnisql_row: dict[str, Any]
) -> dict[str, Any]:
    try:
        question, gold_sql = spider_row["question"], spider_row["query"]
        input_seq = omnisql_row["input_seq"]
        if omnisql_question(input_seq) != question:
            raise DatasetFormatError(f"rows misaligned at train_spider.json {index}")
        schema = extract_omnisql_schema(input_seq)
        system, user = build_skyrl_prompt(schema, "", question)
        return {
            "input_seq": input_seq,
            "output_seq": omnisql_row["output_seq"],
            "db_id": spider_row["db_id"],
            "sql": gold_sql,
            "question": question,
            "schema": schema,
            "data": DataSource.SPIDER.value,
            "external_knowledge": "",
            "data_source": DataSource.SPIDER.value,
            "prompt": [system, user],
            "env_class": _ENV_CLASS,
            "reward_spec": {"ground_truth": gold_sql, "method": _REWARD_METHOD},
            "extra_info": {"index": index, "split": _SPLIT},
        }
    except KeyError as missing:
        raise DatasetFormatError(f"row {index} is missing field {missing}") from missing


@dataclass(frozen=True)
class SchemaNames:
    """A database's table and column names, lowercased, letters and digits only."""

    tables: frozenset[str]
    columns: frozenset[str]


def schema_names(tables_entry: Mapping[str, Any]) -> SchemaNames:
    """Names from one tables.json entry (Spider's and BIRD's share the format)."""
    return SchemaNames(
        tables=frozenset(_normalize(t) for t in tables_entry["table_names_original"]),
        columns=frozenset(
            _normalize(column)
            for _, column in tables_entry["column_names_original"]
            if column != "*"
        ),
    )


@dataclass(frozen=True)
class Leak:
    """Why a candidate database looks like a reference database.

    Attributes:
        reference: The reference database it looks like.
        same_name: The names match once a trailing _<number> is removed.
        table_share: Shared table names over all table names of the two.
        column_share: Shared column names over all column names of the two.
    """

    reference: str
    same_name: bool
    table_share: float
    column_share: float


def find_leaks(
    candidates: Mapping[str, SchemaNames], references: Mapping[str, SchemaNames]
) -> dict[str, Leak]:
    """Candidate databases that look like any reference database.

    A candidate leaks if its name matches a reference's (ignoring a trailing
    _<number>), or it shares at least TABLE_SHARE of table names or COLUMN_SHARE of
    column names with one. Each leaking candidate maps to its closest reference.
    """
    leaks: dict[str, Leak] = {}
    for candidate, names in candidates.items():
        for reference, reference_names in references.items():
            leak = Leak(
                reference=reference,
                same_name=_stem(candidate) == _stem(reference),
                table_share=_share(names.tables, reference_names.tables),
                column_share=_share(names.columns, reference_names.columns),
            )
            alike = (
                leak.same_name
                or leak.table_share >= TABLE_SHARE
                or leak.column_share >= COLUMN_SHARE
            )
            if alike and _closer(leak, leaks.get(candidate)):
                leaks[candidate] = leak
    return leaks


def _closer(leak: Leak, previous: Leak | None) -> bool:
    if previous is None:
        return True
    return (leak.same_name, leak.table_share, leak.column_share) > (
        previous.same_name,
        previous.table_share,
        previous.column_share,
    )


def _normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _stem(db_id: str) -> str:
    return re.sub(r"_?\d+$", "", db_id.lower())


def _share(first: frozenset[str], second: frozenset[str]) -> float:
    union = first | second
    return len(first & second) / len(union) if union else 0.0
