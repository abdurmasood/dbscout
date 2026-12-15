import json

import pytest

from dbscout.gym.repeat_split import (
    SplitError,
    read_screen_exact,
    screen_exact_rate,
    split_rows,
)


def test_split_gives_the_asked_sizes_with_no_row_in_both() -> None:
    result = split_rows(row_count=100, train_size=30, heldout_size=20, seed=7)

    assert (len(result.train), len(result.heldout)) == (30, 20)
    assert not set(result.train) & set(result.heldout)
    assert all(0 <= position < 100 for position in result.train + result.heldout)


def test_split_positions_are_ascending() -> None:
    result = split_rows(row_count=100, train_size=30, heldout_size=20, seed=7)

    assert list(result.train) == sorted(result.train)
    assert list(result.heldout) == sorted(result.heldout)


def test_same_seed_gives_the_same_split() -> None:
    first = split_rows(row_count=2487, train_size=650, heldout_size=200, seed=1)

    second = split_rows(row_count=2487, train_size=650, heldout_size=200, seed=1)

    assert first == second


def test_another_seed_gives_another_split() -> None:
    first = split_rows(row_count=2487, train_size=650, heldout_size=200, seed=1)

    second = split_rows(row_count=2487, train_size=650, heldout_size=200, seed=2)

    assert first != second


def test_asking_for_more_rows_than_exist_is_an_error() -> None:
    with pytest.raises(SplitError, match="only 10 exist"):
        split_rows(row_count=10, train_size=8, heldout_size=3, seed=0)


def test_an_empty_set_is_an_error() -> None:
    with pytest.raises(SplitError, match="at least 1"):
        split_rows(row_count=10, train_size=5, heldout_size=0, seed=0)


def screen_line(index: int, exact: int, samples: int = 5) -> str:
    return json.dumps({"index": index, "exact": exact, "scores": [0.0] * samples})


def test_screen_exact_rate_pools_every_sample_of_the_chosen_questions() -> None:
    screen = read_screen_exact(
        [screen_line(0, 5), "", screen_line(1, 1), screen_line(2, 0)]
    )

    rate = screen_exact_rate([0, 1], screen)

    assert rate == pytest.approx(6 / 10)


def test_a_question_missing_from_the_screen_is_an_error() -> None:
    screen = read_screen_exact([screen_line(0, 5)])

    with pytest.raises(SplitError, match="no screen result"):
        screen_exact_rate([0, 3], screen)


def test_a_repeated_screen_index_is_an_error() -> None:
    with pytest.raises(SplitError, match="appears twice"):
        read_screen_exact([screen_line(4, 1), screen_line(4, 2)])
