import json
import sqlite3
from pathlib import Path

import pytest

from dbscout.data.sqale import (
    build_database,
    find_contained,
    omnisql_schema,
    rows_per_table,
    table_names,
)

DDL = """
CREATE TABLE department (Department_ID INTEGER PRIMARY KEY, Name TEXT);
CREATE TABLE head (head_ID INTEGER PRIMARY KEY, age REAL);
CREATE TABLE management (
    department_ID INTEGER, head_ID INTEGER, position TEXT,
    PRIMARY KEY (department_ID),
    FOREIGN KEY (department_ID) REFERENCES department (Department_ID),
    FOREIGN KEY (head_ID) REFERENCES head (head_ID)
);
CREATE TABLE broken (id INTEGER PRIMARY KEY AUTO_INCREMENT);
CREATE TABLE notes (body TEXT);
"""
CONTENT = {
    "department": [
        {"Department_ID": 1, "Name": "State"},
        {"Department_ID": 2, "Name": "Treasury"},
        {"Department_ID": 2, "Name": "duplicate key"},
    ],
    "head": [
        {"head_ID": 1, "age": 67.0},
        {"head_ID": 2, "age": 68.0},
        {"head_ID": 3, "age": 69.0},
    ],
    "management": [{"department_ID": 2, "head_ID": 5, "position": "lead"}],
    "notes": [{"body": "x" * 60}],
    "missing_table": [{"a": 1}],
}


@pytest.fixture
def database(tmp_path: Path) -> sqlite3.Connection:
    path = tmp_path / "db.sqlite"
    build_database(DDL, json.dumps(CONTENT), path)
    return sqlite3.connect(path)


def test_builds_valid_tables_and_skips_invalid_ddl_and_unknown_tables(database):
    assert table_names(database) == ["department", "head", "management", "notes"]


def test_skips_rows_that_break_a_constraint(database):
    assert rows_per_table(database) == {
        "department": 2,
        "head": 3,
        "management": 1,
        "notes": 1,
    }


def test_refuses_to_overwrite_a_database(tmp_path: Path):
    path = tmp_path / "db.sqlite"
    path.touch()
    with pytest.raises(FileExistsError):
        build_database(DDL, "{}", path)


def test_writes_columns_keys_and_foreign_keys_in_skyrl_prompt_format(database):
    assert omnisql_schema(database, ["management"]) == (
        "CREATE TABLE management (\n"
        "    department_ID INTEGER, -- example: [2]\n"
        "    head_ID INTEGER, -- example: [5]\n"
        "    `position` TEXT, -- example: ['lead']\n"
        "    PRIMARY KEY (department_ID),\n"
        "    CONSTRAINT fk_management_head_ID FOREIGN KEY (head_ID) REFERENCES head (head_ID),\n"
        "    CONSTRAINT fk_management_department_ID FOREIGN KEY (department_ID) "
        "REFERENCES department (Department_ID)\n"
        ");"
    )


def test_shows_two_examples_and_cuts_long_text(database):
    schema = omnisql_schema(database, ["head", "notes"])
    assert "age REAL, -- example: [67.0, 68.0]\n" in schema
    assert f"body TEXT, -- example: ['{'x' * 40}...']\n);" in schema


def test_whole_schema_skips_unknown_requested_tables(database):
    assert omnisql_schema(database, ["head", "nope"]).startswith("CREATE TABLE head (")
    assert omnisql_schema(database).count("CREATE TABLE") == 4


def test_finds_a_reference_contained_in_a_large_candidate():
    references = {
        "financial": (
            frozenset({"account", "loan", "client", "card"}),
            frozenset({"accountid", "amount", "clientid"}),
        ),
        "superhero": (frozenset({"superhero", "power"}), frozenset({"heroname"})),
    }
    tables = frozenset({"account", "loan", "client"} | {f"t{i}" for i in range(100)})
    columns = frozenset({"accountid", "amount", "x"})
    hit = find_contained(tables, columns, references)
    assert hit is not None and hit.reference == "financial"
    assert (hit.tables, hit.columns) == (0.75, pytest.approx(2 / 3))


def test_no_containment_below_threshold():
    references = {
        "financial": (frozenset({"account", "loan"}), frozenset({"amount", "id"}))
    }
    assert (
        find_contained(frozenset({"account", "loan"}), frozenset({"x"}), references)
        is None
    )
