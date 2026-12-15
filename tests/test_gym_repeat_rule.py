import json

import pytest

from dbscout.gym.repeat_rule import Decision, check, exact_rate, heldout_scores


def practice(early: float, late: float) -> dict[int, float]:
    """Steps 1-10 at `early` (alternating +-1 point), 11-30 at `late`."""
    return {
        step: (early + (0.01 if step % 2 else -0.01)) if step <= 10 else late
        for step in range(1, 31)
    }


def heldout(exact_per_question: list[int]) -> dict[int, list[float]]:
    """One question per entry, 5 samples each, that many of them exact."""
    return {
        q: [1.0] * exact + [0.0] * (5 - exact)
        for q, exact in enumerate(exact_per_question)
    }


START = heldout([2, 3, 2, 3, 2, 3, 2, 3, 2, 3])  # 50%


@pytest.mark.parametrize(
    ("late", "end", "decision"),
    [
        (0.55, heldout([3, 3, 3, 3, 2, 3, 2, 3, 2, 3]), Decision.CONTINUE_TO_80),
        (0.55, heldout([2, 3, 2, 3, 2, 3, 2, 3, 2, 3]), Decision.STOP_MEMORIZING),
        (0.51, heldout([5, 5, 5, 5, 5, 5, 5, 5, 5, 5]), Decision.STOP_FLAT),
        (0.45, heldout([2, 3, 2, 3, 2, 3, 2, 3, 2, 3]), Decision.STOP_FLAT),
    ],
)
def test_decision_needs_a_two_point_gain_on_practice_then_on_held_back(
    late: float, end: dict[int, list[float]], decision: Decision
) -> None:
    result = check(practice(0.50, late), START, end)

    assert result.decision is decision


def test_differences_and_standard_errors_are_in_points() -> None:
    end = heldout([3, 3, 3, 3, 3, 3, 3, 3, 3, 3])  # 60%: +1 sample on 5 of 10

    result = check(practice(0.50, 0.55), START, end)

    assert result.d_train == pytest.approx(5.0)
    assert result.d_heldout == pytest.approx(10.0)
    # per question: five +20s and five 0s -> stdev 10.54, / sqrt(10)
    assert result.d_heldout_se == pytest.approx(3.333, abs=1e-3)
    assert result.d_train_se == pytest.approx((1.111 / 10) ** 0.5, abs=1e-3)


def test_missing_practice_step_is_an_error() -> None:
    rates = practice(0.50, 0.55)
    del rates[25]

    with pytest.raises(ValueError, match=r"\[25\]"):
        check(rates, START, START)


def test_evals_over_different_questions_are_an_error() -> None:
    with pytest.raises(ValueError, match="different questions"):
        check(practice(0.50, 0.55), START, heldout([1, 2]))


def dump_line(index: int, score: object) -> str:
    return json.dumps(
        {
            "score": score,
            "env_extras": {"extra_info": {"index": index, "split": "train"}},
        }
    )


def test_heldout_scores_sums_each_samples_token_rewards_by_question() -> None:
    lines = [
        dump_line(7, [0.0, 0.0, 1.0]),
        dump_line(7, [0.0, 0.25]),
        "",
        dump_line(9, -1.0),
    ]

    scores = heldout_scores(lines)

    assert scores == {7: [1.0, 0.25], 9: [-1.0]}


def test_exact_rate_counts_only_full_rewards() -> None:
    assert exact_rate({1: [1.0, 0.5], 2: [1.0, -1.0]}) == pytest.approx(0.5)
