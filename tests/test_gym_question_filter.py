import json

import pytest

from dbscout.gym.question_filter import (
    PassRate,
    PassRateError,
    filter_questions,
    read_pass_rates,
)


def row(index: int) -> dict:
    return {"db_id": "db", "extra_info": {"index": index, "split": "train"}}


def test_keeps_only_questions_answered_right_sometimes() -> None:
    rows = [row(0), row(1), row(2), row(3)]
    rates = {0: PassRate(5, 5), 1: PassRate(0, 5), 2: PassRate(1, 5), 3: PassRate(4, 5)}

    result = filter_questions(rows, rates)

    assert [kept["extra_info"]["index"] for kept in result.kept] == [2, 3]
    assert (result.all_right, result.all_wrong) == (1, 1)


def test_a_question_without_a_pass_rate_is_an_error() -> None:
    with pytest.raises(PassRateError, match="no pass rate for extra_info.index 7"):
        filter_questions([row(7)], {})


def test_reads_one_pass_rate_per_line() -> None:
    lines = [
        json.dumps({"index": 3, "passes": 2, "samples": 5}),
        "",
        json.dumps({"index": 9, "passes": 0, "samples": 5}),
    ]

    assert read_pass_rates(lines) == {3: PassRate(2, 5), 9: PassRate(0, 5)}


def test_a_repeated_index_is_an_error() -> None:
    line = json.dumps({"index": 3, "passes": 2, "samples": 5})

    with pytest.raises(PassRateError, match="appears twice"):
        read_pass_rates([line, line])


def test_a_line_without_samples_is_an_error() -> None:
    with pytest.raises(PassRateError, match="no 'samples'"):
        read_pass_rates([json.dumps({"index": 3, "passes": 2})])


def test_more_passes_than_samples_is_an_error() -> None:
    with pytest.raises(PassRateError, match="impossible"):
        PassRate(6, 5)
