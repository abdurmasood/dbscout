import pytest

from dbscout.gym.heldout_db_rule import Decision, check


def heldout(exact_per_question: list[int]) -> dict[int, list[float]]:
    """One question per entry, 5 samples each, that many of them exact."""
    return {
        q: [1.0] * exact + [0.0] * (5 - exact)
        for q, exact in enumerate(exact_per_question)
    }


START = heldout([2, 3, 2, 3, 2, 3, 2, 3, 2, 3])  # 50%


def test_continues_when_the_held_out_rate_is_up_two_points() -> None:
    now = heldout([3, 3, 2, 3, 2, 3, 2, 3, 2, 3])  # 52%

    result = check(20, START, now)

    assert result.d_heldout == pytest.approx(2.0)
    assert result.decision is Decision.CONTINUE


def test_stops_when_the_held_out_rate_is_up_less_than_two_points() -> None:
    now = heldout([2, 3, 2, 3, 2, 3, 2, 3, 2, 3])

    result = check(20, START, now)

    assert result.decision is Decision.STOP


def test_stops_when_the_held_out_rate_falls() -> None:
    now = heldout([0, 0, 0, 0, 0, 0, 0, 0, 0, 0])

    result = check(30, START, now)

    assert result.step == 30
    assert result.decision is Decision.STOP


def test_standard_error_is_paired_by_question_in_points() -> None:
    now = heldout([3, 3, 3, 3, 3, 3, 3, 3, 3, 3])  # +1 sample on 5 of 10

    result = check(30, START, now)

    assert result.d_heldout == pytest.approx(10.0)
    # per question: five +20s and five 0s -> stdev 10.54, / sqrt(10)
    assert result.d_heldout_se == pytest.approx(3.333, abs=1e-3)


def test_partial_credit_does_not_count_as_exact() -> None:
    now = {q: [0.5] * 5 for q in START}

    result = check(20, START, now)

    assert result.d_heldout == pytest.approx(-50.0)


def test_evals_of_different_questions_are_an_error() -> None:
    now = heldout([2, 3])

    with pytest.raises(ValueError, match="different questions"):
        check(20, START, now)


def test_a_question_with_no_samples_is_an_error() -> None:
    now = dict(START) | {0: []}

    with pytest.raises(ValueError, match="no samples"):
        check(20, START, now)
