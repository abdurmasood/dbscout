"""Run 7's round-30 check: does repeating 650 questions help, on them and on new ones?

T is the practice exact-answer rate of a training step (its 320 samples). H is the
held-back exact-answer rate of an in-training eval (200 questions x 5 samples).

- dT = mean T over steps 21-30 minus mean T over steps 1-10, in points.
- dH = H at step 30 minus H at step 0, in points.

"Up" is at least +2 points. Both up: continue toward step 80. dT up and dH not up:
stop (the model memorizes the practice questions). dT not up: stop. Pure, apart from
reading SkyRL's eval dump lines.
"""

import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from dbscout.gym.scoring import EXACT_SCORE

EARLY_STEPS = range(1, 11)
LATE_STEPS = range(21, 31)
CHECK_STEP = 30
UP_POINTS = 2.0


class Decision(StrEnum):
    """What to do after the round-30 check."""

    CONTINUE_TO_80 = "continue_to_80"
    STOP_MEMORIZING = "stop_memorizing"
    STOP_FLAT = "stop_flat"


@dataclass(frozen=True)
class Check:
    """The round-30 check, in percentage points.

    Attributes:
        d_train: dT, late practice rate minus early practice rate.
        d_train_se: dT's standard error (two independent means of 10 steps).
        d_heldout: dH, held-back rate at step 30 minus step 0.
        d_heldout_se: dH's standard error, paired by question.
        decision: What the rule says.
    """

    d_train: float
    d_train_se: float
    d_heldout: float
    d_heldout_se: float
    decision: Decision


def heldout_scores(lines: Iterable[str]) -> dict[int, list[float]]:
    """Each question's rewards from one SkyRL eval dump (<data_source>.jsonl).

    Keys are extra_info.index. SkyRL stores a reward per response token, with the
    whole reward on one token, so a sample's reward is the sum.
    """
    found: dict[int, list[float]] = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        score = row["score"]
        reward = float(sum(score)) if isinstance(score, list) else float(score)
        index = row["env_extras"]["extra_info"]["index"]
        found.setdefault(index, []).append(reward)
    return found


def exact_rate(scores: Mapping[int, Sequence[float]]) -> float:
    """Share of all samples that are exact (0 to 1).

    Raises:
        ValueError: If there are no samples.
    """
    rewards = [reward for question in scores.values() for reward in question]
    if not rewards:
        raise ValueError("no samples")
    return sum(reward == EXACT_SCORE for reward in rewards) / len(rewards)


def check(
    train_rates: Mapping[int, float],
    heldout_start: Mapping[int, Sequence[float]],
    heldout_end: Mapping[int, Sequence[float]],
) -> Check:
    """Applies the round-30 rule.

    Args:
        train_rates: Practice exact rate (0 to 1) per training step.
        heldout_start: Held-back rewards per question at step 0.
        heldout_end: Held-back rewards per question at step 30.

    Raises:
        ValueError: If a step is missing, or the two evals cover different questions.
    """
    missing = [s for s in (*EARLY_STEPS, *LATE_STEPS) if s not in train_rates]
    if missing:
        raise ValueError(f"missing practice rates for steps {missing}")
    if set(heldout_start) != set(heldout_end):
        raise ValueError("the two held-back evals cover different questions")
    early = [100 * train_rates[step] for step in EARLY_STEPS]
    late = [100 * train_rates[step] for step in LATE_STEPS]
    d_train = statistics.fmean(late) - statistics.fmean(early)
    d_train_se = (
        statistics.variance(early) / len(early) + statistics.variance(late) / len(late)
    ) ** 0.5
    per_question = [
        100 * (_exact_share(heldout_end[q]) - _exact_share(heldout_start[q]))
        for q in heldout_start
    ]
    d_heldout = 100 * (exact_rate(heldout_end) - exact_rate(heldout_start))
    d_heldout_se = statistics.stdev(per_question) / len(per_question) ** 0.5
    return Check(
        d_train, d_train_se, d_heldout, d_heldout_se, _decide(d_train, d_heldout)
    )


def _exact_share(rewards: Sequence[float]) -> float:
    return sum(reward == EXACT_SCORE for reward in rewards) / len(rewards)


def _decide(d_train: float, d_heldout: float) -> Decision:
    if d_train < UP_POINTS:
        return Decision.STOP_FLAT
    if d_heldout < UP_POINTS:
        return Decision.STOP_MEMORIZING
    return Decision.CONTINUE_TO_80
