"""Sorts GRPO groups (one question's samples) by whether their scores tie.

GRPO's advantage is a sample's score minus its group's mean, so a group whose
samples all score the same teaches nothing. Pure: scores in, kinds out.
"""

from collections.abc import Sequence
from enum import StrEnum

from dbscout.gym.scoring import EXACT_SCORE, FORMAT_SCORE, WRONG_SCORE

# dbscout eval records sample k of a question as "<id>#<k>".
_SAMPLE_SEPARATOR = "#"


class GroupKind(StrEnum):
    """Whether a group's scores tie, and at what value."""

    ALL_RIGHT = "all_right"  # every sample exact (1.0)
    ALL_WRONG = "all_wrong"  # every sample 0
    ALL_FORMAT = "all_format"  # every sample -1
    TIED_OTHER = "tied_other"  # every sample the same near-miss score
    MIXED = "mixed"  # at least two different scores: GRPO learns from it


def classify(scores: Sequence[float]) -> GroupKind:
    """Returns the kind of a group with these scores.

    Raises:
        ValueError: If scores is empty.
    """
    if not scores:
        raise ValueError("a group needs at least one score")
    if len(set(scores)) > 1:
        return GroupKind.MIXED
    tied = {
        EXACT_SCORE: GroupKind.ALL_RIGHT,
        WRONG_SCORE: GroupKind.ALL_WRONG,
        FORMAT_SCORE: GroupKind.ALL_FORMAT,
    }
    return tied.get(scores[0], GroupKind.TIED_OTHER)


def question_of(example_id: str) -> str:
    """The question a sample's id belongs to: "bird-train-17#3" -> "bird-train-17"."""
    return example_id.split(_SAMPLE_SEPARATOR, 1)[0]
