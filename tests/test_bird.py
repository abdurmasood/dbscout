import json
from pathlib import Path
from typing import Any

import pytest

from dbscout.data.bird import load_bird_dev
from dbscout.data.databases import build_bird_dev_root
from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource, Example
from dbscout.data.prompt import PromptVariant, build_skyrl_prompt
from dbscout.env.episode import Episode

SCHEMA = "CREATE TABLE orders (id INTEGER, status TEXT);"
BIRD_DATA_DIR = Path.home() / "data" / "sql" / "db_files" / "data"
BIRD_DEV_DIR = BIRD_DATA_DIR / "bird" / "dev_20240627"


def bird_row(
    question_id: int, sql: str = "SELECT COUNT(*) FROM orders"
) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "db_id": "shop",
        "question": f"Question {question_id}?",
        "evidence": "status 'S' means shipped",
        "SQL": sql,
        "difficulty": "simple",
    }


def omnisql_row(sql: str = "SELECT COUNT(*) FROM orders") -> dict[str, str]:
    return {
        "input_seq": f"Task Overview:\nDatabase Schema:\n{SCHEMA}\n"
        "This schema describes the database's structure, including tables...",
        "output_seq": sql,
    }


def write_files(
    tmp_path: Path, bird_rows: list[dict[str, Any]], omnisql_rows: list[dict[str, str]]
) -> tuple[Path, Path]:
    bird_json, omnisql_json = tmp_path / "dev.json", tmp_path / "dev_bird.json"
    bird_json.write_text(json.dumps(bird_rows))
    omnisql_json.write_text(json.dumps(omnisql_rows))
    return bird_json, omnisql_json


def test_loads_each_question_as_a_bird_example(tmp_path: Path) -> None:
    bird_json, omnisql_json = write_files(tmp_path, [bird_row(7)], [omnisql_row()])

    examples = load_bird_dev(bird_json, omnisql_json)

    assert examples == [
        Example(
            id="bird-dev-7",
            db_id="shop",
            data_source=DataSource.BIRD,
            question="Question 7?",
            gold_sql="SELECT COUNT(*) FROM orders",
            prompt=build_skyrl_prompt(
                SCHEMA, "status 'S' means shipped", "Question 7?"
            ),
            evidence="status 'S' means shipped",
            difficulty="simple",
        )
    ]


def test_prompt_variant_reaches_every_question(tmp_path: Path) -> None:
    bird_json, omnisql_json = write_files(tmp_path, [bird_row(7)], [omnisql_row()])

    examples = load_bird_dev(
        bird_json, omnisql_json, prompt_variant=PromptVariant.CHECK_FINAL_SQL
    )

    assert examples[0].prompt == build_skyrl_prompt(
        SCHEMA,
        "status 'S' means shipped",
        "Question 7?",
        PromptVariant.CHECK_FINAL_SQL,
    )


def test_limit_returns_only_the_first_questions(tmp_path: Path) -> None:
    bird_json, omnisql_json = write_files(
        tmp_path, [bird_row(i) for i in range(3)], [omnisql_row()] * 3
    )

    examples = load_bird_dev(bird_json, omnisql_json, limit=2)

    assert [example.id for example in examples] == ["bird-dev-0", "bird-dev-1"]


def test_raises_when_files_have_different_row_counts(tmp_path: Path) -> None:
    bird_json, omnisql_json = write_files(
        tmp_path, [bird_row(0), bird_row(1)], [omnisql_row()]
    )

    with pytest.raises(DatasetFormatError, match="row counts"):
        load_bird_dev(bird_json, omnisql_json)


def test_raises_when_rows_are_misaligned(tmp_path: Path) -> None:
    bird_json, omnisql_json = write_files(
        tmp_path, [bird_row(0, sql="SELECT 1")], [omnisql_row(sql="SELECT 2")]
    )

    with pytest.raises(DatasetFormatError, match="misaligned"):
        load_bird_dev(bird_json, omnisql_json)


@pytest.mark.skipif(not BIRD_DEV_DIR.exists(), reason="BIRD dev not extracted")
def test_correct_sql_of_real_bird_dev_questions_scores_one(tmp_path: Path) -> None:
    examples = load_bird_dev(
        BIRD_DEV_DIR / "dev.json", BIRD_DATA_DIR / "dev_bird.json", limit=5
    )
    db_root = build_bird_dev_root(BIRD_DEV_DIR / "dev_databases", tmp_path / "root")

    rewards = []
    for example in examples:
        episode = Episode(example, db_root=db_root)
        episode.reset()
        answer = f"<think>Use the known answer.</think><solution>{example.gold_sql}</solution>"
        rewards.append(episode.step(answer).reward)

    assert rewards == [1.0] * 5
