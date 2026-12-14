"""Sorts screened training questions by whether their samples give GRPO a signal.

The screen runs the base model n times on every training question and scores each
sample with gym v1. A question is kept for training when its n scores are not all
equal: then GRPO's advantages are not all 0. Pure: scores in, kinds and rows out.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from dbscout.gym.groups import GroupKind, classify
from dbscout.gym.scoring import EXACT_SCORE


class ScreenKind(StrEnum):
    """What one question's samples scored, as the screen reports it."""

    ALL_EXACT = "all_exact"  # every sample 1.0
    ALL_ZERO = "all_zero"  # every sample 0
    TIED_PARTIAL = "tied_partial"  # every sample the same near-miss score
    ALL_FORMAT = "all_format"  # every sample -1
    SOME_EXACT = "some_exact"  # 1 to n-1 samples exact: kept
    NO_EXACT_DIFFERING = "no_exact_differing"  # none exact, scores differ: kept


LEARNABLE = frozenset({ScreenKind.SOME_EXACT, ScreenKind.NO_EXACT_DIFFERING})

_TIED = {
    GroupKind.ALL_RIGHT: ScreenKind.ALL_EXACT,
    GroupKind.ALL_WRONG: ScreenKind.ALL_ZERO,
    GroupKind.TIED_OTHER: ScreenKind.TIED_PARTIAL,
    GroupKind.ALL_FORMAT: ScreenKind.ALL_FORMAT,
}


@dataclass(frozen=True)
class ScreenedQuestion:
    """One question's screen result.

    Attributes:
        question: Its id, e.g. "bird-train-17".
        index: Its extra_info.index in the training parquet.
        scores: Gym v1 scores of its samples, by sample number.
    """

    question: str
    index: int
    scores: tuple[float, ...]

    @property
    def exact(self) -> int:
        return sum(score == EXACT_SCORE for score in self.scores)

    @property
    def kind(self) -> ScreenKind:
        return screen_kind(self.scores)

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "index": self.index,
            "exact": self.exact,
            "scores": list(self.scores),
            "kind": self.kind.value,
        }


def screen_kind(scores: Sequence[float]) -> ScreenKind:
    """Returns the screen kind of one question's sample scores.

    Raises:
        ValueError: If scores is empty.
    """
    group = classify(scores)
    if group is not GroupKind.MIXED:
        return _TIED[group]
    if any(score == EXACT_SCORE for score in scores):
        return ScreenKind.SOME_EXACT
    return ScreenKind.NO_EXACT_DIFFERING


def screened_questions(
    scores_by_sample: Mapping[str, float], index_of: Mapping[str, int], samples: int
) -> list[ScreenedQuestion]:
    """Collects each question's sample scores, in index_of's order.

    Args:
        scores_by_sample: Gym v1 score of every sample, keyed "<question>#<k>".
        index_of: Every screened question's extra_info.index, keyed by question id.
        samples: Samples per question; k runs from 0 to samples - 1.

    Raises:
        ValueError: If a sample is missing, or a score belongs to no listed question.
    """
    expected = {f"{q}#{k}" for q in index_of for k in range(samples)}
    missing = sorted(expected - scores_by_sample.keys())
    unexpected = sorted(scores_by_sample.keys() - expected)
    if missing or unexpected:
        raise ValueError(
            f"{len(missing)} missing samples (e.g. {missing[:3]}), "
            f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})"
        )
    return [
        ScreenedQuestion(
            question=question,
            index=index,
            scores=tuple(scores_by_sample[f"{question}#{k}"] for k in range(samples)),
        )
        for question, index in index_of.items()
    ]


def count_kinds(questions: Iterable[ScreenedQuestion]) -> dict[str, int]:
    """Questions per screen kind (every kind listed, zeros included), and kept."""
    counts = {kind.value: 0 for kind in ScreenKind}
    for question in questions:
        counts[question.kind.value] += 1
    counts["kept"] = sum(counts[kind.value] for kind in LEARNABLE)
    return counts
