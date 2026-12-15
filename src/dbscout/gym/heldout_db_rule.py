"""The held-out-database check: does training help on databases it never saw?

H is the exact-answer rate on the held-out databases' questions (heldout_dbs.parquet,
5 samples each), scored before training and every 10 steps. dH at step N is H at N
minus H at step 0, paired by question, in points.

At each check step (20, then 30) dH must be "up", at least +2 points; otherwise stop
and don't score BIRD dev. After the last step, BIRD dev scores the final export if
its dH is up, else the step-30 export (kept by KEEP_EXPORTS=30). Pure.
"""

import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from dbscout.gym.scoring import EXACT_SCORE

CHECK_STEPS = (20, 30)
UP_POINTS = 2.0


class Decision(StrEnum):
    """What to do after a held-out-database check."""

    CONTINUE = "continue"
    STOP = "stop"


@dataclass(frozen=True)
class Check:
    """One held-out-database check, in percentage points.

    Attributes:
        step: The step whose eval is compared with step 0's.
        d_heldout: dH, H at this step minus H at step 0.
        d_heldout_se: dH's standard error, paired by question.
        decision: CONTINUE if dH is at least UP_POINTS, else STOP.
    """

    step: int
    d_heldout: float
    d_heldout_se: float
    decision: Decision


def check(
    step: int,
    heldout_start: Mapping[int, Sequence[float]],
    heldout_now: Mapping[int, Sequence[float]],
) -> Check:
    """Compares one eval with step 0's, question by question.

    Args:
        step: The step of heldout_now.
        heldout_start: Rewards per question (extra_info.index) at step 0.
        heldout_now: Rewards per question at this step.

    Raises:
        ValueError: If the evals cover different questions, a question has no
            samples, or there are fewer than 2 questions.
    """
    if set(heldout_start) != set(heldout_now):
        raise ValueError("the two held-out evals cover different questions")
    if len(heldout_start) < 2:
        raise ValueError("need at least 2 questions for a standard error")
    per_question = [
        100 * (_exact_share(heldout_now[q]) - _exact_share(heldout_start[q]))
        for q in heldout_start
    ]
    d_heldout = 100 * (_pooled_rate(heldout_now) - _pooled_rate(heldout_start))
    d_heldout_se = statistics.stdev(per_question) / len(per_question) ** 0.5
    decision = Decision.CONTINUE if d_heldout >= UP_POINTS else Decision.STOP
    return Check(step, d_heldout, d_heldout_se, decision)


def _exact_share(rewards: Sequence[float]) -> float:
    if not rewards:
        raise ValueError("a question has no samples")
    return sum(reward == EXACT_SCORE for reward in rewards) / len(rewards)


def _pooled_rate(scores: Mapping[int, Sequence[float]]) -> float:
    rewards = [reward for question in scores.values() for reward in question]
    return sum(reward == EXACT_SCORE for reward in rewards) / len(rewards)
