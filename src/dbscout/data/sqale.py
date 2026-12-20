"""Builds SQaLe-2's databases as SQLite files and writes their schema the way OmniSQL does.

SQaLe-2 (trl-lab/SQaLe-2-text-to-SQL-Schemas, MIT) stores each database as DDL plus
its rows as JSON. build_database follows the SQaLe library's own build_database
(github.com/trl-lab/SQaLe-Library, sqale/deserialize.py, MIT) with the standard
library only, so no new dependency is needed: DDL statements SQLite rejects and rows
that break a constraint are skipped, as there.

omnisql_schema writes a database's tables in the text format of SkyRL's prompts (see
the Spider and SynSQL rows of train.parquet): each column with its declared type and
up to two example values, then the primary key and the foreign keys.

Pure apart from SQLite: no parquet, no network. scripts/train/build_sqale2_screen.py
does the rest.
"""

import json
import re
import sqlite3
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_FLOAT_MAX = 1.7976931348623157e308
# OmniSQL shows at most two distinct values per column; long text is cut so one
# column cannot fill the prompt.
_EXAMPLES = 2
_EXAMPLE_CHARS = 40
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# Column names SkyRL's prompts wrap in backticks (`position` in SynSQL rows).
_RESERVED = frozenset(
    [
        "add",
        "all",
        "alter",
        "and",
        "as",
        "asc",
        "between",
        "by",
        "case",
        "check",
        "column",
        "constraint",
        "create",
        "cross",
        "current",
        "date",
        "default",
        "delete",
        "desc",
        "distinct",
        "drop",
        "else",
        "end",
        "except",
        "exists",
        "from",
        "full",
        "group",
        "having",
        "in",
        "index",
        "inner",
        "insert",
        "intersect",
        "into",
        "is",
        "join",
        "key",
        "left",
        "like",
        "limit",
        "natural",
        "not",
        "null",
        "of",
        "on",
        "or",
        "order",
        "outer",
        "position",
        "primary",
        "references",
        "right",
        "select",
        "set",
        "table",
        "then",
        "time",
        "to",
        "transaction",
        "union",
        "unique",
        "update",
        "using",
        "values",
        "when",
        "where",
        "with",
    ]
)


def build_database(full_schema: str, schema_content: str, path: Path) -> None:
    """Writes one SQaLe-2 database to a new SQLite file.

    Args:
        full_schema: The row's DDL, every CREATE TABLE statement in one string.
        schema_content: The row's JSON object of table name to list of row objects.
        path: A file that does not exist yet.

    Raises:
        FileExistsError: If path exists.
    """
    if path.exists():
        raise FileExistsError(path)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = OFF")
        connection.execute("PRAGMA journal_mode = OFF")
        connection.execute("PRAGMA synchronous = OFF")
        for statement in _split_ddl(full_schema):
            try:
                connection.execute(statement)
            except sqlite3.Error:
                pass
        content = json.loads(schema_content) if schema_content else {}
        if isinstance(content, dict):
            for table, rows in content.items():
                _insert_rows(connection, table, rows)
        connection.commit()
        connection.execute("PRAGMA journal_mode = DELETE")
    finally:
        connection.close()


def _split_ddl(ddl: str) -> list[str]:
    return [s.strip() for s in re.split(r";\s*", ddl) if s.strip()]


def _quote(identifier: str) -> str:
    return '"' + str(identifier).replace('"', '""') + '"'


def _insert_rows(connection: sqlite3.Connection, table: str, rows: Any) -> None:
    if not isinstance(rows, list):
        return
    rows = [row for row in rows if isinstance(row, dict)]
    if not rows:
        return
    columns = list(rows[0].keys())
    insert = (
        f"INSERT OR IGNORE INTO {_quote(table)} ({', '.join(map(_quote, columns))}) "
        f"VALUES ({', '.join('?' * len(columns))})"
    )
    for row in rows:
        try:
            connection.execute(insert, [_storable(row.get(c)) for c in columns])
        except (sqlite3.Error, OverflowError):
            pass


def _storable(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return max(_INT64_MIN, min(_INT64_MAX, value))
    if isinstance(value, float):
        return max(-_FLOAT_MAX, min(_FLOAT_MAX, value))
    return value


def table_names(connection: sqlite3.Connection) -> list[str]:
    """User tables in creation order."""
    return [
        name
        for (name,) in connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name NOT LIKE 'sqlite_%' ORDER BY rowid"
        )
    ]


def rows_per_table(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        table: connection.execute(f"SELECT COUNT(*) FROM {_quote(table)}").fetchone()[0]
        for table in table_names(connection)
    }


def column_names(connection: sqlite3.Connection, table: str) -> list[str]:
    return [row[1] for row in connection.execute(f"PRAGMA table_info({_quote(table)})")]


def omnisql_schema(
    connection: sqlite3.Connection, tables: Iterable[str] | None = None
) -> str:
    """The schema text of SkyRL's prompts, for all tables or the given ones.

    Args:
        connection: An open database.
        tables: Tables to include, in this order; None for every table. Names not in
            the database are skipped.

    Returns:
        One CREATE TABLE block per table, separated by a blank line.
    """
    existing = table_names(connection)
    wanted = existing if tables is None else [t for t in tables if t in existing]
    return "\n\n".join(_table_block(connection, table) for table in wanted)


def _table_block(connection: sqlite3.Connection, table: str) -> str:
    info = list(connection.execute(f"PRAGMA table_info({_quote(table)})"))
    # As in SkyRL's prompts: every column line ends "TYPE, -- example: [...]" (the
    # comma before the comment), and only the constraint lines are comma-joined.
    columns = [
        f"    {_name(name)} {declared or 'TEXT'}, -- example: "
        f"{_examples(connection, table, name)}"
        for _, name, declared, _, _, _ in info
    ]
    constraints = []
    keys = [name for _, name, _, _, _, pk in sorted(info, key=lambda r: r[5]) if pk]
    if keys:
        constraints.append(f"    PRIMARY KEY ({', '.join(map(_name, keys))})")
    for fk in connection.execute(f"PRAGMA foreign_key_list({_quote(table)})"):
        _, _, parent, child_column, parent_column = fk[:5]
        constraints.append(
            f"    CONSTRAINT fk_{table}_{child_column} FOREIGN KEY "
            f"({_name(child_column)}) REFERENCES {_name(parent)} "
            f"({_name(parent_column or child_column)})"
        )
    body = "\n".join(columns + ([",\n".join(constraints)] if constraints else []))
    return f"CREATE TABLE {_name(table)} (\n{body}\n);"


def _name(identifier: str) -> str:
    if _IDENTIFIER.fullmatch(identifier) and identifier.lower() not in _RESERVED:
        return identifier
    return f"`{identifier}`"


def _examples(connection: sqlite3.Connection, table: str, column: str) -> str:
    values = [
        value
        for (value,) in connection.execute(
            f"SELECT DISTINCT {_quote(column)} FROM {_quote(table)} "
            f"WHERE {_quote(column)} IS NOT NULL LIMIT {_EXAMPLES}"
        )
    ]
    return "[" + ", ".join(_example(value) for value in values) + "]"


def _example(value: Any) -> str:
    if isinstance(value, str):
        text = value if len(value) <= _EXAMPLE_CHARS else value[:_EXAMPLE_CHARS] + "..."
        return repr(text)
    if isinstance(value, bytes):
        return "<blob>"
    return repr(value)


@dataclass(frozen=True)
class Containment:
    """How much of a reference database's names a candidate database holds.

    Attributes:
        reference: The reference database.
        tables: Share of the reference's table names that the candidate also has.
        columns: Share of the reference's column names that the candidate also has.
    """

    reference: str
    tables: float
    columns: float


def find_contained(
    candidate_tables: frozenset[str],
    candidate_columns: frozenset[str],
    references: Mapping[str, tuple[frozenset[str], frozenset[str]]],
    threshold: float = 0.5,
) -> Containment | None:
    """The reference most contained in a candidate, if both shares reach threshold.

    A SQaLe-2 database has a median of 113 tables, so a whole BIRD database could sit
    inside one with a low Jaccard share; this checks containment instead. Names are
    compared normalized the way dbscout.data.spider_train does.
    """
    best: Containment | None = None
    for reference, (tables, columns) in references.items():
        found = Containment(
            reference,
            len(tables & candidate_tables) / len(tables) if tables else 0.0,
            len(columns & candidate_columns) / len(columns) if columns else 0.0,
        )
        reaches = found.tables >= threshold and found.columns >= threshold
        if reaches and (
            best is None or (found.tables, found.columns) > (best.tables, best.columns)
        ):
            best = found
    return best
