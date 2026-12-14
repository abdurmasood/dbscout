import json

import pytest

from dbscout.data.train_filter import (
    DROPPED_LIST,
    DroppedList,
    DroppedListError,
    DroppedQuestion,
    DropReason,
    drop_reason,
    is_date_dependent,
    kept_indices,
)

ROWS = frozenset({("a", 1), ("b", 2)})
SHA = "f" * 64


def dropped_list(*dropped: DroppedQuestion, train_rows: int = 4) -> DroppedList:
    return DroppedList(train_sha256=SHA, train_rows=train_rows, dropped=dropped)


# drop_reason / is_date_dependent


def test_keeps_a_question_whose_correct_sql_returns_rows() -> None:
    # Arrange
    sql = "SELECT name, id FROM users WHERE age > 30"

    # Act
    reason = drop_reason(sql, ROWS)

    # Assert
    assert reason is None


def test_drops_a_question_whose_correct_sql_returns_no_rows() -> None:
    sql = "SELECT name FROM users WHERE age > 300"

    reason = drop_reason(sql, frozenset())

    assert reason is DropReason.EMPTY_RESULT


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM t WHERE year > strftime('%Y', 'now') - 5",
        'SELECT date("now")',
        "SELECT * FROM s WHERE s.expired_at > CURRENT_TIMESTAMP",
        "SELECT * FROM s WHERE day = current_date",
        "SELECT current_time",
        "SELECT julianday() - julianday(created)",
        "SELECT date ( )",
        "SELECT strftime('%Y') - birth_year FROM people",
    ],
)
def test_drops_a_question_whose_correct_sql_reads_the_current_date(sql: str) -> None:
    reason = drop_reason(sql, ROWS)

    assert reason is DropReason.DATE_DEPENDENT


def test_date_dependence_wins_over_an_empty_result() -> None:
    sql = "SELECT * FROM t WHERE year = strftime('%Y', 'now')"

    reason = drop_reason(sql, frozenset())

    assert reason is DropReason.DATE_DEPENDENT


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT strftime('%Y', hire_date) FROM staff",
        "SELECT date(created_at, 'localtime') FROM orders",
        "SELECT julianday(end_date) - julianday(start_date) FROM trips",
        "SELECT known_now, current_dates FROM snapshot",
        "SELECT * FROM t WHERE note = 'nowhere'",
    ],
)
def test_does_not_flag_date_functions_applied_to_stored_values(sql: str) -> None:
    flagged = is_date_dependent(sql)

    assert not flagged


def test_a_correct_sql_that_fails_to_run_is_an_error() -> None:
    sql = "SELECT missing FROM nowhere_table"

    with pytest.raises(ValueError, match="failed to run"):
        drop_reason(sql, None)


# kept_indices


def test_keeps_every_row_not_listed_in_original_order() -> None:
    decision = dropped_list(
        DroppedQuestion(1, "b", DropReason.EMPTY_RESULT),
        DroppedQuestion(3, "d", DropReason.DATE_DEPENDENT),
    )

    kept = kept_indices(decision, SHA, ["a", "b", "c", "d"])

    assert kept == [0, 2]


def test_refuses_a_train_file_other_than_the_one_decided_on() -> None:
    decision = dropped_list(DroppedQuestion(1, "b", DropReason.EMPTY_RESULT))

    with pytest.raises(DroppedListError, match="SHA-256"):
        kept_indices(decision, "0" * 64, ["a", "b", "c", "d"])


def test_refuses_a_row_count_other_than_the_one_decided_on() -> None:
    decision = dropped_list(train_rows=5)

    with pytest.raises(DroppedListError, match="has 4 rows"):
        kept_indices(decision, SHA, ["a", "b", "c", "d"])


@pytest.mark.parametrize("index", [-1, 4])
def test_refuses_a_dropped_index_out_of_range(index: int) -> None:
    decision = dropped_list(DroppedQuestion(index, "x", DropReason.EMPTY_RESULT))

    with pytest.raises(DroppedListError, match="out of range"):
        kept_indices(decision, SHA, ["a", "b", "c", "d"])


def test_refuses_a_dropped_index_listed_twice() -> None:
    decision = dropped_list(
        DroppedQuestion(1, "b", DropReason.EMPTY_RESULT),
        DroppedQuestion(1, "b", DropReason.DATE_DEPENDENT),
    )

    with pytest.raises(DroppedListError, match="listed twice"):
        kept_indices(decision, SHA, ["a", "b", "c", "d"])


def test_refuses_a_dropped_row_whose_db_id_does_not_match() -> None:
    decision = dropped_list(DroppedQuestion(2, "b", DropReason.EMPTY_RESULT))

    with pytest.raises(DroppedListError, match="row 2 has db_id 'c'"):
        kept_indices(decision, SHA, ["a", "b", "c", "d"])


def test_list_survives_a_round_trip_through_json() -> None:
    decision = dropped_list(DroppedQuestion(3, "d", DropReason.DATE_DEPENDENT))

    text = decision.to_json({"about": "test"})

    assert DroppedList.from_json(text) == decision
    assert json.loads(text)["about"] == "test"


# The committed list


def test_committed_list_drops_294_of_653_and_keeps_359() -> None:
    raw = json.loads(DROPPED_LIST.read_text())

    decision = DroppedList.from_json(DROPPED_LIST.read_text())

    reasons = [d.reason for d in decision.dropped]
    assert decision.train_rows == 653
    assert reasons.count(DropReason.EMPTY_RESULT) == 272
    assert reasons.count(DropReason.DATE_DEPENDENT) == 22
    assert decision.expected_kept == raw["kept"] == 359
    assert len({d.index for d in decision.dropped}) == len(decision.dropped)
    assert all(0 <= d.index < 653 for d in decision.dropped)


def test_committed_list_keeps_5_full_batches_of_64_per_epoch() -> None:
    decision = DroppedList.from_json(DROPPED_LIST.read_text())

    steps_per_epoch = decision.expected_kept // 64

    # qwen3_4b_small.sh runs 6 epochs for 30 steps.
    assert steps_per_epoch * 6 == 30
