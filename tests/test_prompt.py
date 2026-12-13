from pathlib import Path

import pytest

from dbscout.data.errors import DatasetFormatError
from dbscout.data.prompt import build_skyrl_prompt, extract_omnisql_schema

SKYRL_DATA_DIR = Path.home() / "data" / "sql"


def test_user_message_puts_schema_knowledge_and_question_in_skyrl_slots() -> None:
    _, user = build_skyrl_prompt(
        schema="CREATE TABLE t (x INTEGER);",
        external_knowledge="x is a count",
        question="How many?",
    )

    assert user == {
        "role": "user",
        "content": "{db_details}:CREATE TABLE t (x INTEGER);;\n"
        " {external_knowledge}: x is a count;\n"
        " {question}: How many?",
    }


def test_system_message_is_skyrls_template_with_unfilled_placeholders() -> None:
    system, _ = build_skyrl_prompt(schema="s", external_knowledge="", question="q")

    assert system["role"] == "system"
    assert "{db_details}" in system["content"]
    assert "<solution>...</solution>" in system["content"]


def test_rebuilds_every_prompt_in_skyrls_dataset_exactly() -> None:
    parquet = pytest.importorskip("pyarrow.parquet")
    paths = [SKYRL_DATA_DIR / "train.parquet", SKYRL_DATA_DIR / "validation.parquet"]
    if not all(path.exists() for path in paths):
        pytest.skip("SkyRL-SQL-653 dataset not downloaded")
    rows = [row for path in paths for row in parquet.read_table(path).to_pylist()]

    mismatches = [
        row["extra_info"]
        for row in rows
        if list(
            build_skyrl_prompt(
                row["schema"], row["external_knowledge"], row["question"]
            )
        )
        != row["prompt"]
    ]

    assert len(rows) == 1687
    assert mismatches == []


def test_extracts_schema_between_omnisql_markers() -> None:
    input_seq = (
        "Task Overview:\n...\nDatabase Schema:\nCREATE TABLE t (x INTEGER);\n"
        "This schema describes the database's structure, including tables..."
    )

    assert extract_omnisql_schema(input_seq) == "CREATE TABLE t (x INTEGER);"


def test_raises_when_omnisql_schema_markers_are_missing() -> None:
    with pytest.raises(DatasetFormatError):
        extract_omnisql_schema("Task Overview: no schema here")
