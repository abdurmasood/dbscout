import json
from pathlib import Path
from typing import Any

import pytest

from dbscout.data.bird import load_bird_dev
from dbscout.data.bird_train import (
    GoldRun,
    bird_drop_reason,
    build_bird_train_rows,
    find_dev_overlap,
)
from dbscout.data.errors import DatasetFormatError
from dbscout.data.prompt import build_skyrl_prompt
from dbscout.data.train_filter import DropReason

SCHEMA = "CREATE TABLE orders (id INTEGER, status TEXT);"
EVIDENCE = "shipped refers to status = 'S';"
ROWS = frozenset({(1,), (2,)})
BIRD_TRAIN_DIR = Path.home() / "data" / "bird_train"


def bird_row(
    question: str = "How many orders shipped?", evidence: str = EVIDENCE
) -> dict[str, Any]:
    return {
        "db_id": "shop",
        "question": question,
        "evidence": evidence,
        "SQL": "SELECT COUNT(*) FROM orders WHERE status = 'S'",
    }


def omnisql_row(
    question: str = "How many orders shipped?", evidence: str = EVIDENCE
) -> dict[str, str]:
    asked = f"{evidence}\n{question}" if evidence else question
    return {
        "input_seq": f"Task Overview:\nDatabase Schema:\n{SCHEMA}\n"
        "This schema describes the database's structure, including tables...\n\n"
        f"Question:\n{asked}\n\nInstructions:\n- ...",
        "output_seq": "### Step-by-Step Solution: ...",
    }


# build_bird_train_rows


def test_builds_a_row_with_skyrl_train_columns_and_the_dev_prompt() -> None:
    # Arrange
    bird_rows, omnisql_rows = [bird_row()], [omnisql_row()]

    # Act
    [row] = build_bird_train_rows(bird_rows, omnisql_rows)

    # Assert
    sql = "SELECT COUNT(*) FROM orders WHERE status = 'S'"
    assert row == {
        "input_seq": omnisql_rows[0]["input_seq"],
        "output_seq": "### Step-by-Step Solution: ...",
        "db_id": "shop",
        "sql": sql,
        "question": "How many orders shipped?",
        "schema": SCHEMA,
        "data": "bird",
        "external_knowledge": EVIDENCE,
        "data_source": "bird",
        "prompt": list(
            build_skyrl_prompt(SCHEMA, EVIDENCE, "How many orders shipped?")
        ),
        "env_class": "text2sql",
        "reward_spec": {"ground_truth": sql, "method": "rule"},
        "extra_info": {"index": 0, "split": "train"},
    }


def test_builds_the_same_prompt_as_bird_dev_for_the_same_question(
    tmp_path: Path,
) -> None:
    # Arrange: the same question as a BIRD dev row, loaded the way dbscout eval does.
    dev_row = {**bird_row(), "question_id": 0, "difficulty": "simple"}
    dev_omnisql = {**omnisql_row(), "output_seq": dev_row["SQL"]}
    (tmp_path / "dev.json").write_text(json.dumps([dev_row]))
    (tmp_path / "dev_bird.json").write_text(json.dumps([dev_omnisql]))
    [dev_example] = load_bird_dev(tmp_path / "dev.json", tmp_path / "dev_bird.json")

    # Act
    [row] = build_bird_train_rows([bird_row()], [omnisql_row()])

    # Assert
    assert row["prompt"] == list(dev_example.prompt)


def test_a_question_without_evidence_gets_an_empty_hint() -> None:
    [row] = build_bird_train_rows([bird_row(evidence="")], [omnisql_row(evidence="")])

    assert row["external_knowledge"] == ""
    assert " {external_knowledge}: ;\n" in row["prompt"][1]["content"]


def test_extra_info_index_is_the_position_in_train_json() -> None:
    questions = ["First?", "Second?", "Third?"]

    rows = build_bird_train_rows(
        [bird_row(q) for q in questions], [omnisql_row(q) for q in questions]
    )

    assert [row["extra_info"]["index"] for row in rows] == [0, 1, 2]


def test_raises_when_files_have_different_row_counts() -> None:
    with pytest.raises(DatasetFormatError, match="row counts"):
        build_bird_train_rows([bird_row(), bird_row()], [omnisql_row()])


def test_raises_when_rows_are_misaligned() -> None:
    with pytest.raises(DatasetFormatError, match="misaligned"):
        build_bird_train_rows([bird_row("First?")], [omnisql_row("Second?")])


def test_raises_when_the_evidence_differs() -> None:
    with pytest.raises(DatasetFormatError, match="misaligned"):
        build_bird_train_rows(
            [bird_row(evidence="one hint")], [omnisql_row(evidence="another hint")]
        )


def test_raises_when_a_field_is_missing() -> None:
    row = bird_row()
    del row["evidence"]

    with pytest.raises(DatasetFormatError, match="evidence"):
        build_bird_train_rows([row], [omnisql_row()])


# bird_drop_reason


def test_keeps_a_question_whose_correct_sql_returns_rows() -> None:
    reason = bird_drop_reason("SELECT id FROM orders", GoldRun(ROWS))

    assert reason is None


def test_drops_a_question_whose_correct_sql_returns_no_rows() -> None:
    reason = bird_drop_reason("SELECT id FROM orders WHERE 0", GoldRun(frozenset()))

    assert reason is DropReason.EMPTY_RESULT


def test_drops_a_question_whose_correct_sql_reads_the_current_date() -> None:
    reason = bird_drop_reason("SELECT date('now')", GoldRun(ROWS))

    assert reason is DropReason.DATE_DEPENDENT


def test_drops_a_question_whose_correct_sql_fails() -> None:
    reason = bird_drop_reason("SELECT nope FROM orders", GoldRun(None))

    assert reason is DropReason.GOLD_ERROR


def test_drops_a_question_whose_correct_sql_times_out() -> None:
    reason = bird_drop_reason("SELECT slow()", GoldRun(None, timed_out=True))

    assert reason is DropReason.GOLD_TIMEOUT


def test_date_dependence_wins_over_a_timeout() -> None:
    reason = bird_drop_reason(
        "SELECT * FROM t WHERE d < CURRENT_DATE", GoldRun(None, timed_out=True)
    )

    assert reason is DropReason.DATE_DEPENDENT


# find_dev_overlap


def test_finds_no_overlap_between_disjoint_sets() -> None:
    train = [{"db_id": "shop", "question": "How many orders?"}]
    dev = [{"db_id": "school", "question": "How many pupils?"}]

    overlap = find_dev_overlap(train, dev)

    assert not overlap


def test_finds_a_shared_database() -> None:
    train = [{"db_id": "shop", "question": "How many orders?"}]
    dev = [{"db_id": "shop", "question": "How many pupils?"}]

    overlap = find_dev_overlap(train, dev)

    assert overlap.db_ids == {"shop"}


def test_finds_a_shared_question_despite_case_and_spacing() -> None:
    train = [{"db_id": "shop", "question": "How many  orders?"}]
    dev = [{"db_id": "school", "question": "how many orders?"}]

    overlap = find_dev_overlap(train, dev)

    assert overlap.questions == {"how many orders?"}


# Real data, when downloaded


@pytest.mark.skipif(
    not (BIRD_TRAIN_DIR / "bird" / "train" / "train.json").exists()
    or not (BIRD_TRAIN_DIR / "omnisql" / "train_bird.json").exists(),
    reason="BIRD train not downloaded",
)
def test_pairs_every_real_bird_train_question() -> None:
    rows = build_bird_train_rows(
        json.loads((BIRD_TRAIN_DIR / "bird" / "train" / "train.json").read_text()),
        json.loads((BIRD_TRAIN_DIR / "omnisql" / "train_bird.json").read_text()),
    )

    assert len(rows) == 9428
    assert len({row["db_id"] for row in rows}) == 69
