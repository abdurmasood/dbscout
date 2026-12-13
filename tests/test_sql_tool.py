import sqlite3
import time
from pathlib import Path

import pytest

from dbscout.env.sql_tool import run_sql


def test_returns_header_and_rows_for_select(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT id, status FROM orders WHERE id <= 2 ORDER BY id")

    assert output.splitlines() == [
        "id | status",
        "1 | SHIPPED",
        "2 | CANCELED",
        "(2 rows)",
    ]


def test_renders_null_values_as_null(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT total FROM orders WHERE id = 4")

    assert output.splitlines() == ["total", "NULL", "(1 row)"]


def test_reports_zero_rows_when_nothing_matches(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT id FROM orders WHERE status = 'cancelled'")

    assert output.splitlines() == ["id", "(0 rows)"]


def test_caps_rows_and_says_output_was_truncated(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT id FROM orders ORDER BY id", max_rows=2)

    assert output.splitlines() == [
        "id",
        "1",
        "2",
        "(showing first 2 rows; more rows exist)",
    ]


def test_rejects_writes_and_leaves_database_unchanged(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "DELETE FROM orders")

    assert output.startswith("ERROR:")
    with sqlite3.connect(tiny_db) as connection:
        remaining = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    connection.close()
    assert remaining == 5


def test_returns_sql_errors_as_text_instead_of_raising(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELEC id FROM orders")

    assert output.startswith("ERROR:")
    assert "syntax error" in output


def test_rejects_multiple_statements(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT 1; SELECT 2")

    assert output.startswith("ERROR:")


def test_stops_queries_that_exceed_the_timeout(tiny_db: Path) -> None:
    endless_query = (
        "WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter) "
        "SELECT COUNT(*) FROM counter"
    )

    started = time.monotonic()
    output = run_sql(tiny_db, endless_query, timeout_s=0.2)
    elapsed = time.monotonic() - started

    assert output.startswith("ERROR:")
    assert "timed out" in output
    assert elapsed < 2.0


def test_raises_when_database_file_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_sql(tmp_path / "missing.sqlite", "SELECT 1")


def test_rejects_attach_so_no_other_file_can_be_created(tiny_db: Path) -> None:
    new_file = tiny_db.parent / "created_by_model.sqlite"

    output = run_sql(tiny_db, f"ATTACH DATABASE 'file:{new_file}?mode=rwc' AS other")

    assert output.startswith("ERROR:")
    assert not new_file.exists()


def test_rejects_vacuum_into_so_no_copy_can_be_written(tiny_db: Path) -> None:
    copy_path = tiny_db.parent / "copy.sqlite"

    output = run_sql(tiny_db, f"VACUUM INTO '{copy_path}'")

    assert output.startswith("ERROR:")
    assert not copy_path.exists()


@pytest.mark.parametrize(
    "query",
    [
        "SELECT name FROM sqlite_master WHERE type = 'table'",
        "PRAGMA table_info(orders)",
        "SELECT DISTINCT status FROM orders",
        "SELECT id, SUM(total) OVER (ORDER BY id) FROM orders",
        "SELECT a.id FROM orders a JOIN orders b ON a.id = b.id WHERE a.status LIKE 'SHIP%'",
        "SELECT CAST(total AS INTEGER), CASE WHEN total > 20 THEN 'big' END FROM orders",
        "SELECT strftime('%Y', '2026-05-01'), (SELECT MAX(total) FROM orders)",
        "SELECT status FROM orders UNION SELECT 'NEW' ORDER BY 1",
    ],
)
def test_allows_queries_the_agent_needs_to_explore(tiny_db: Path, query: str) -> None:
    output = run_sql(tiny_db, query)

    assert not output.startswith("ERROR:"), output


@pytest.mark.parametrize(
    "query", ["PRAGMA cache_size = 1", "PRAGMA journal_mode", "PRAGMA user_version"]
)
def test_rejects_pragmas_that_are_not_schema_introspection(
    tiny_db: Path, query: str
) -> None:
    output = run_sql(tiny_db, query)

    assert output.startswith("ERROR:")


def test_rejects_values_too_large_to_hold_in_memory(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT randomblob(50000000)")

    assert output.startswith("ERROR:")


def test_caps_total_output_size(tiny_db: Path) -> None:
    output = run_sql(tiny_db, "SELECT printf('%.5000c', 'x') FROM orders", max_rows=50)

    assert len(output) <= 9_000 + 200
    assert "(output truncated" in output
