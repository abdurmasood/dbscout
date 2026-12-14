from pathlib import Path
from typing import Any

import pytest

from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource
from dbscout.data.questions import examples_from_rows, load_questions, repeat_samples

SYSTEM = {"role": "system", "content": "You are a data scientist."}
USER = {"role": "user", "content": "Database Schema: ... Question: How many orders?"}


def train_row(index: int, data: str = "bird", hint: str = "") -> dict[str, Any]:
    return {
        "db_id": "shop",
        "data": data,
        "question": f"Question {index}?",
        "external_knowledge": hint,
        "prompt": [SYSTEM, USER],
        "reward_spec": {
            "ground_truth": "SELECT COUNT(*) FROM orders",
            "method": "rule",
        },
        "extra_info": {"index": index, "split": "train"},
        "env_class": "text2sql",
    }


def test_row_becomes_an_example_with_its_own_prompt_and_correct_sql() -> None:
    rows = [train_row(17, hint="status 'S' means shipped")]

    [example] = examples_from_rows(rows)

    assert example.id == "bird-train-17"
    assert example.db_id == "shop"
    assert example.data_source is DataSource.BIRD
    assert example.question == "Question 17?"
    assert example.gold_sql == "SELECT COUNT(*) FROM orders"
    assert example.prompt == (SYSTEM, USER)
    assert example.evidence == "status 'S' means shipped"
    assert example.difficulty is None


def test_empty_hint_is_recorded_as_no_evidence() -> None:
    [example] = examples_from_rows([train_row(3, hint="")])

    assert example.evidence is None


def test_limit_keeps_only_the_first_rows() -> None:
    rows = [train_row(index) for index in (5, 9, 2)]

    examples = examples_from_rows(rows, limit=2)

    assert [example.id for example in examples] == ["bird-train-5", "bird-train-9"]


def test_row_without_correct_sql_is_rejected() -> None:
    row = train_row(1)
    del row["reward_spec"]

    with pytest.raises(DatasetFormatError, match="reward_spec"):
        examples_from_rows([row])


def test_row_with_an_unknown_data_source_is_rejected() -> None:
    with pytest.raises(DatasetFormatError, match="unknown data source"):
        examples_from_rows([train_row(1, data="wikisql")])


def test_samples_repeat_each_question_with_a_numbered_id() -> None:
    examples = examples_from_rows([train_row(4), train_row(8)])

    repeated = repeat_samples(examples, 3)

    assert [example.id for example in repeated] == [
        "bird-train-4#0",
        "bird-train-4#1",
        "bird-train-4#2",
        "bird-train-8#0",
        "bird-train-8#1",
        "bird-train-8#2",
    ]
    assert all(example.prompt == (SYSTEM, USER) for example in repeated)


def test_one_sample_keeps_the_ids_unchanged() -> None:
    examples = examples_from_rows([train_row(4)])

    assert repeat_samples(examples, 1) == examples


def test_samples_below_one_are_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        repeat_samples([], 0)


def test_loads_a_parquet_written_in_the_training_format(tmp_path: Path) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    path = tmp_path / "sample.parquet"
    pq.write_table(pyarrow.Table.from_pylist([train_row(11), train_row(12)]), path)

    examples = load_questions(path)

    assert [example.id for example in examples] == ["bird-train-11", "bird-train-12"]
    assert examples[0].prompt == (SYSTEM, USER)
