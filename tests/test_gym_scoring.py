import pytest

from dbscout.gym.scoring import (
    NEAR_MISS_CEILING,
    Outcome,
    align_columns,
    near_miss,
    score_rows,
)

NAMES = frozenset({("Ann",), ("Bob",), ("Cy",), ("Dee",)})


def test_same_rows_in_any_order_score_exact() -> None:
    answer = frozenset({("Bob", 2), ("Ann", 1)})
    correct = frozenset({("Ann", 1), ("Bob", 2)})

    score = score_rows(answer, correct)

    assert (score.outcome, score.value) == (Outcome.EXACT, 1.0)


def test_integer_and_real_one_are_the_same_value() -> None:
    # SQLite returns 1.0 for a REAL; Python's == (and skyrl-gym) treat it as 1.
    score = score_rows(frozenset({(1,)}), frozenset({(1.0,)}))

    assert score.outcome is Outcome.EXACT


def test_text_one_is_not_integer_one() -> None:
    score = score_rows(frozenset({("1",)}), frozenset({(1,)}))

    assert (score.outcome, score.value) == (Outcome.WRONG_ROWS, 0.0)


def test_missing_rows_score_a_near_miss_by_f1() -> None:
    answer = frozenset({("Ann",), ("Bob",)})

    score = score_rows(answer, NAMES)

    # precision 1, recall 0.5: F1 = 2/3
    assert score.outcome is Outcome.NEAR_MISS
    assert score.value == pytest.approx(NEAR_MISS_CEILING * 2 / 3)


def test_extra_rows_cost_as_much_as_missing_ones() -> None:
    superset = NAMES | {("Eve",), ("Fay",), ("Gus",), ("Hal",)}
    subset = frozenset({("Ann",), ("Bob",)})

    assert near_miss(superset, NAMES) == pytest.approx(near_miss(subset, NAMES))


def test_dumping_a_whole_table_scores_almost_nothing() -> None:
    table = frozenset((f"name{i}", i, f"city{i % 7}") for i in range(1000))
    correct = frozenset({("name1",), ("name2",)})

    score = score_rows(table, correct)

    # 3 columns for 1 and 2 rows of 1,000: 0.5 * (4/1002) * (1/3)
    assert score.outcome is Outcome.NEAR_MISS
    assert score.value < 0.001


def test_reordered_columns_score_the_near_miss_ceiling() -> None:
    answer = frozenset({(1, "Ann"), (2, "Bob")})
    correct = frozenset({("Ann", 1), ("Bob", 2)})

    score = score_rows(answer, correct)

    assert (score.outcome, score.value) == (Outcome.NEAR_MISS, NEAR_MISS_CEILING)


def test_an_extra_column_halves_an_otherwise_right_answer() -> None:
    answer = frozenset({("Ann", 30), ("Bob", 40)})
    correct = frozenset({("Ann",), ("Bob",)})

    assert near_miss(answer, correct) == pytest.approx(NEAR_MISS_CEILING / 2)


def test_a_missing_column_halves_an_otherwise_right_answer() -> None:
    answer = frozenset({("Ann",), ("Bob",)})
    correct = frozenset({("Ann", 30), ("Bob", 40)})

    assert near_miss(answer, correct) == pytest.approx(NEAR_MISS_CEILING / 2)


def test_right_values_in_wrong_pairs_score_nothing() -> None:
    answer = frozenset({("Ann", 40), ("Bob", 30)})
    correct = frozenset({("Ann", 30), ("Bob", 40)})

    score = score_rows(answer, correct)

    assert (score.outcome, score.value) == (Outcome.WRONG_ROWS, 0.0)


def test_a_wrong_number_scores_zero() -> None:
    score = score_rows(frozenset({(41,)}), frozenset({(42,)}))

    assert (score.outcome, score.value) == (Outcome.WRONG_ROWS, 0.0)


def test_no_rows_score_zero() -> None:
    score = score_rows(frozenset(), NAMES)

    assert (score.outcome, score.value) == (Outcome.NO_ROWS, 0.0)


def test_empty_answer_to_empty_correct_result_is_exact_as_in_skyrl_gym() -> None:
    score = score_rows(frozenset(), frozenset())

    assert score.outcome is Outcome.EXACT


def test_failed_answer_sql_scores_zero() -> None:
    score = score_rows(None, NAMES)

    assert (score.outcome, score.value) == (Outcome.SQL_ERROR, 0.0)


def test_failed_correct_sql_scores_zero() -> None:
    score = score_rows(NAMES, None)

    assert (score.outcome, score.value) == (Outcome.GOLD_ERROR, 0.0)


def test_null_rows_match_each_other_like_skyrl_gym() -> None:
    answer = frozenset({("Ann", None), ("Bob", 2)})
    correct = frozenset({("Ann", None), ("Bob", 2)})

    assert score_rows(answer, correct).outcome is Outcome.EXACT


def test_null_values_never_align_columns() -> None:
    answer = frozenset({(None, "x"), (None, "y")})
    correct = frozenset({(None,), ("Ann",)})

    assert align_columns(answer, correct) == []


def test_alignment_prefers_the_column_holding_the_correct_values() -> None:
    answer = frozenset({(7, "Ann", 1), (8, "Bob", 2)})
    correct = frozenset({("Ann", 1), ("Bob", 2)})

    assert align_columns(answer, correct) == [(0, 1), (1, 2)]


def test_alignment_breaks_ties_by_position() -> None:
    answer = frozenset({(1, 1)})
    correct = frozenset({(1, 1)})

    assert align_columns(answer, correct) == [(0, 0), (1, 1)]


@pytest.mark.parametrize(
    "answer",
    [
        frozenset({("Ann",)}),
        NAMES | {("Eve",)},
        frozenset({("Ann", 1), ("Bob", 2), ("Cy", 3), ("Dee", 4)}),
        frozenset({("Ann",), ("Bob",), ("Cy",), ("Zed",)}),
    ],
)
def test_near_miss_never_reaches_an_exact_match(answer: frozenset) -> None:
    value = near_miss(answer, NAMES)

    assert 0.0 < value < 1.0
    assert value <= NEAR_MISS_CEILING
