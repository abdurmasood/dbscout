import pytest

from dbscout.gym.stop_rule import Decision, check


def rates(early: float, late: float, last: int = 30) -> dict[int, float]:
    """Steps 1-10 at `early` (alternating +-1 point), the rest at `late`."""
    return {
        step: (early + (0.01 if step % 2 else -0.01)) if step <= 10 else late
        for step in range(1, last + 1)
    }


@pytest.mark.parametrize(
    ("late", "decision"),
    [
        (0.52, Decision.CONTINUE_TO_80),
        (0.53, Decision.CONTINUE_TO_80),
        (0.51, Decision.CONTINUE_TO_40),
        (0.50, Decision.STOP),
        (0.45, Decision.STOP),
    ],
)
def test_step_30_decides_from_the_gain_in_points(
    late: float, decision: Decision
) -> None:
    result = check(rates(0.50, late), at_step=30)

    assert result.decision is decision


def test_step_40_continues_only_with_a_two_point_gain() -> None:
    assert check(rates(0.50, 0.52, last=40), 40).decision is Decision.CONTINUE_TO_80
    assert check(rates(0.50, 0.515, last=40), 40).decision is Decision.STOP


def test_difference_noise_and_standard_error_are_in_points() -> None:
    result = check(rates(0.50, 0.53), at_step=30)

    assert result.difference == pytest.approx(3.0)
    # Steps 1-10 alternate 49% and 51%: sample std sqrt(10/9) points.
    assert result.baseline_std == pytest.approx((10 / 9) ** 0.5)
    assert result.standard_error == pytest.approx(((10 / 9) / 10) ** 0.5)


def test_a_missing_step_is_rejected() -> None:
    incomplete = rates(0.5, 0.5)
    del incomplete[25]

    with pytest.raises(ValueError, match=r"missing rates for steps \[25\]"):
        check(incomplete, 30)


def test_only_steps_30_and_40_are_checks() -> None:
    with pytest.raises(ValueError, match="not 20"):
        check(rates(0.5, 0.5), 20)
