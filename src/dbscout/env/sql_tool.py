"""The SQL tool the agent calls to explore a database.

SQL errors are returned to the model as text rather than raised, so the model
can read the message and fix its query. Harness errors (such as a missing
database file) raise, because they are our bugs, not the model's.
"""

import sqlite3
import time
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

# SQLite calls the progress handler every N virtual-machine instructions.
# 10k keeps the overhead negligible while checking the deadline many times per second.
_PROGRESS_CHECK_INTERVAL = 10_000

# Everything a read query needs. All other actions are denied, including ATTACH and
# VACUUM INTO: mode=ro protects only the main file, and those can write new files.
# TRANSACTION is allowed because SkyRL wraps every query in BEGIN ... ROLLBACK.
_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
        sqlite3.SQLITE_TRANSACTION,
    }
)

# PRAGMAs are checked by name: only ones that describe the schema.
_ALLOWED_PRAGMAS = frozenset(
    {
        "table_info",
        "table_xinfo",
        "table_list",
        "index_list",
        "index_info",
        "index_xinfo",
        "foreign_key_list",
    }
)

# Largest string or blob a query may produce. Stops queries like randomblob(1e9)
# from allocating huge values before the output cap ever applies.
_MAX_VALUE_BYTES = 1_000_000

# Matches SkyRL's 9000-character observation threshold.
_MAX_OUTPUT_CHARS = 9_000


def run_sql(
    db_path: Path, query: str, max_rows: int = 50, timeout_s: float = 5.0
) -> str:
    """Runs one read-only SQL statement and formats the result for the model.

    Args:
        db_path: Path to an existing SQLite database file.
        query: A single SQL statement.
        max_rows: Most rows to return; the output says when more exist.
        timeout_s: Seconds before the query is stopped.

    Returns:
        A pipe-separated table with a row-count footer, or "ERROR: <message>".

    Raises:
        FileNotFoundError: If db_path does not exist.
    """
    if not db_path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    deadline = time.monotonic() + timeout_s
    with closing(connect_read_only(db_path)) as connection:
        connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _MAX_VALUE_BYTES)
        connection.set_progress_handler(
            lambda: int(time.monotonic() > deadline), _PROGRESS_CHECK_INTERVAL
        )
        try:
            cursor = connection.execute(query)
            column_names = [column[0] for column in cursor.description or []]
            rows = cursor.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning) as error:
            if time.monotonic() > deadline:
                return f"ERROR: query timed out after {timeout_s:g}s"
            return f"ERROR: {error}"

    return _cap_output(_format_table(column_names, rows, max_rows))


def connect_read_only(
    db_path: Path, check_same_thread: bool = True
) -> sqlite3.Connection:
    """Opens a SQLite connection that can only read.

    mode=ro makes SQLite refuse writes to this file; the authorizer blocks
    everything else that could write, such as ATTACH creating new files.

    Args:
        db_path: Path to the database file.
        check_same_thread: Passed to sqlite3.connect.

    Returns:
        The connection.
    """
    connection = sqlite3.connect(
        f"{db_path.resolve().as_uri()}?mode=ro",
        uri=True,
        check_same_thread=check_same_thread,
    )
    connection.set_authorizer(_authorize_read_only)
    return connection


def _authorize_read_only(action: int, name: str | None, *_details: str | None) -> int:
    if action == sqlite3.SQLITE_PRAGMA:
        allowed = name is not None and name.lower() in _ALLOWED_PRAGMAS
    else:
        allowed = action in _ALLOWED_ACTIONS
    return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY


def _cap_output(text: str) -> str:
    if len(text) <= _MAX_OUTPUT_CHARS:
        return text
    return (
        text[:_MAX_OUTPUT_CHARS]
        + f"\n(output truncated at {_MAX_OUTPUT_CHARS} characters)"
    )


def _format_table(
    column_names: list[str], rows: Sequence[Sequence[Any]], max_rows: int
) -> str:
    shown_rows = rows[:max_rows]
    lines = [" | ".join(column_names)]
    lines += [" | ".join(_format_value(value) for value in row) for row in shown_rows]

    if len(rows) > max_rows:
        lines.append(f"(showing first {max_rows} rows; more rows exist)")
    else:
        lines.append(f"({len(shown_rows)} row{'' if len(shown_rows) == 1 else 's'})")
    return "\n".join(lines)


def _format_value(value: Any) -> str:
    return "NULL" if value is None else str(value)
