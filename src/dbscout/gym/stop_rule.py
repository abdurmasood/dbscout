"""Run 6's stop rule: keep training only while the practice exact-answer rate rises.

D compares the mean exact-answer rate of a late window of steps with steps 1-10,
in percentage points. At step 30 (window 21-30): D >= 2 continues to step 80,
0 < D < 2 continues to step 40, D <= 0 stops at 30. At step 40 (window 31-40):
D40 >= 2 continues to 80, otherwise it stops at 40. Pure: rates in, decision out.
"""

import statistics
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

BASELINE_STEPS = range(1, 11)
WINDOWS = {30: range(21, 31), 40: range(31, 41)}
CONTINUE_POINTS = 2.0


class Decision(StrEnum):
    """What to do after the check."""

    CONTINUE_TO_80 = "continue_to_80"
    CONTINUE_TO_40 = "continue_to_40"
    STOP = "stop"


@dataclass(frozen=True)
class Check:
    """One stop check.

    Attributes:
        at_step: 30 or 40.
        difference: Mean rate of the window minus steps 1-10, in points.
        standard_error: Standard error of that difference, in points (two
            independent means of 10 steps, sample standard deviations).
        baseline_std: Standard deviation of the per-step rate over steps 1-10, in
            points: the step-to-step noise.
        decision: What the rule says.
    """

    at_step: int
    difference: float
    standard_error: float
    baseline_std: float
    decision: Decision


def check(rates: Mapping[int, float], at_step: int) -> Check:
    """Applies the rule at step 30 or 40 to per-step exact-answer rates (0 to 1).

    Raises:
        ValueError: If at_step is not 30 or 40, or a step the check needs is missing.
    """
    if at_step not in WINDOWS:
        raise ValueError(f"the rule checks at steps 30 and 40, not {at_step}")
    needed = [*BASELINE_STEPS, *WINDOWS[at_step]]
    missing = [step for step in needed if step not in rates]
    if missing:
        raise ValueError(f"missing rates for steps {missing}")
    early = [100 * rates[step] for step in BASELINE_STEPS]
    late = [100 * rates[step] for step in WINDOWS[at_step]]
    difference = statistics.fmean(late) - statistics.fmean(early)
    standard_error = (
        statistics.variance(early) / len(early) + statistics.variance(late) / len(late)
    ) ** 0.5
    return Check(
        at_step=at_step,
        difference=difference,
        standard_error=standard_error,
        baseline_std=statistics.stdev(early),
        decision=_decide(at_step, difference),
    )


def _decide(at_step: int, difference: float) -> Decision:
    if difference >= CONTINUE_POINTS:
        return Decision.CONTINUE_TO_80
    if at_step == 30 and difference > 0:
        return Decision.CONTINUE_TO_40
    return Decision.STOP
