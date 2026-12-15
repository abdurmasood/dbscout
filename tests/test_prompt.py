from pathlib import Path

import pytest

from dbscout.data.errors import DatasetFormatError
from dbscout.data.prompt import (
    PromptVariant,
    build_skyrl_prompt,
    extract_omnisql_schema,
    system_prompt,
    system_prompt_sha256,
)

SKYRL_DATA_DIR = Path.home() / "data" / "sql"
SKYRL_PROMPT_SHA256 = "ccf3eb3a1a2f665c0abb08796216e05d0c615e758daf5c6b49f6fac938b37376"
CHECK_LINE = (
    "- Before you give the final <solution>, run your final SQL once in a <sql> block "
    "and check that its result makes sense.\n"
)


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


def test_default_system_prompt_keeps_skyrls_hash() -> None:
    sha256 = system_prompt_sha256()

    assert sha256 == SKYRL_PROMPT_SHA256


def test_default_prompt_is_the_skyrl_variant() -> None:
    default = build_skyrl_prompt(schema="s", external_knowledge="k", question="q")

    variant = build_skyrl_prompt("s", "k", "q", PromptVariant.SKYRL)

    assert default == variant


def test_check_final_sql_variant_adds_one_line_after_the_final_answer_line() -> None:
    skyrl = system_prompt(PromptVariant.SKYRL)

    checked = system_prompt(PromptVariant.CHECK_FINAL_SQL)

    final_answer_line = next(
        line for line in skyrl.splitlines(keepends=True) if "If you find" in line
    )
    assert checked.replace(CHECK_LINE, "", 1) == skyrl
    assert final_answer_line + CHECK_LINE in checked


def test_check_final_sql_variant_changes_only_the_system_message() -> None:
    skyrl_system, skyrl_user = build_skyrl_prompt("s", "k", "q")

    system, user = build_skyrl_prompt("s", "k", "q", PromptVariant.CHECK_FINAL_SQL)

    assert user == skyrl_user
    assert system["content"] != skyrl_system["content"]


def test_check_final_sql_variant_has_its_own_hash() -> None:
    sha256 = system_prompt_sha256(PromptVariant.CHECK_FINAL_SQL)

    assert sha256 == (
        "d9d555d8106fa374795eac42715e2d71fae59af2d83bacee2ecb6a27b525f2f2"
    )
