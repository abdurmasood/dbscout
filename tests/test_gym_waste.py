import pytest

from dbscout.gym.scoring import NEAR_MISS_CEILING
from dbscout.gym.waste import (
    MAX_TOTAL_WASTE_PENALTY,
    MAX_WASTE_PENALTY,
    WasteLog,
    apply_waste_penalty,
)


def test_first_run_of_a_query_is_not_waste() -> None:
    log = WasteLog()

    log.record("SELECT 1", timed_out=False)
    log.record("SELECT 2", timed_out=False)

    assert (log.queries, log.wasted) == (2, 0)


def test_a_repeat_differing_only_in_whitespace_is_waste() -> None:
    log = WasteLog()

    log.record("SELECT  1\n", timed_out=False)
    log.record(" SELECT 1", timed_out=False)

    assert (log.repeats, log.wasted) == (1, 1)


def test_a_repeat_that_also_times_out_counts_once() -> None:
    log = WasteLog()

    log.record("SELECT slow", timed_out=True)
    log.record("SELECT slow", timed_out=True)

    assert (log.repeats, log.timeouts, log.wasted) == (1, 2, 2)


def test_penalty_is_off_by_default() -> None:
    assert apply_waste_penalty(1.0, wasted=3, per_query=0.0) == 1.0


def test_penalty_lowers_a_positive_score_per_wasted_query() -> None:
    assert apply_waste_penalty(1.0, wasted=2, per_query=0.05) == pytest.approx(0.9)


def test_penalty_never_lowers_a_wrong_answer_or_a_format_failure() -> None:
    assert apply_waste_penalty(0.0, wasted=5, per_query=0.05) == 0.0
    assert apply_waste_penalty(-1.0, wasted=5, per_query=0.05) == -1.0


def test_penalty_never_takes_a_near_miss_below_zero() -> None:
    assert apply_waste_penalty(0.01, wasted=5, per_query=0.05) == 0.0


def test_an_exact_answer_beats_every_near_miss_however_much_is_wasted() -> None:
    worst_exact = apply_waste_penalty(1.0, wasted=100, per_query=MAX_WASTE_PENALTY)

    assert worst_exact == pytest.approx(1.0 - MAX_TOTAL_WASTE_PENALTY)
    assert worst_exact > NEAR_MISS_CEILING


@pytest.mark.parametrize("per_query", [-0.01, MAX_WASTE_PENALTY + 0.01])
def test_rejects_a_penalty_out_of_range(per_query: float) -> None:
    with pytest.raises(ValueError, match="waste penalty"):
        apply_waste_penalty(1.0, wasted=1, per_query=per_query)
