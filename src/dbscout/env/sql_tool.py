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
_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
        sqlite3.SQLITE_PRAGMA,
    }
)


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
    with closing(_connect_read_only(db_path)) as connection:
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

    return _format_table(column_names, rows, max_rows)


def _connect_read_only(db_path: Path) -> sqlite3.Connection:
    # mode=ro makes SQLite refuse writes to this file; the authorizer blocks the rest.
    connection = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    connection.set_authorizer(_authorize_read_only)
    return connection


def _authorize_read_only(action: int, *_details: str | None) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED_ACTIONS else sqlite3.SQLITE_DENY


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
