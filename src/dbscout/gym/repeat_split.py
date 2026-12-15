"""Run 7's split: a small training set to repeat, and a held-back set to check it.

Draws two disjoint random sets of row positions from a question file with a fixed
seed, and gives the base model's exact-answer rate on each from the question screen
(runs/bird-train-screen-20261215/selected/per_question.jsonl). Pure: no files.
"""

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass


class SplitError(ValueError):
    """The split cannot be drawn, or a question has no screen result."""


@dataclass(frozen=True)
class Split:
    """Row positions of each set, ascending, with no position in both.

    Attributes:
        train: Positions of the training rows.
        heldout: Positions of the held-back rows.
    """

    train: tuple[int, ...]
    heldout: tuple[int, ...]


def split_rows(row_count: int, train_size: int, heldout_size: int, seed: int) -> Split:
    """Draws train_size + heldout_size distinct positions of row_count, then splits them.

    Both sets come from one random.Random(seed).sample, so the same seed and sizes
    always give the same sets.

    Raises:
        SplitError: If a size is below 1 or both together exceed row_count.
    """
    if train_size < 1 or heldout_size < 1:
        raise SplitError(f"sizes must be at least 1, not {train_size}, {heldout_size}")
    if train_size + heldout_size > row_count:
        raise SplitError(
            f"{train_size} + {heldout_size} rows asked for, only {row_count} exist"
        )
    drawn = random.Random(seed).sample(range(row_count), train_size + heldout_size)
    return Split(
        train=tuple(sorted(drawn[:train_size])),
        heldout=tuple(sorted(drawn[train_size:])),
    )


def read_screen_exact(lines: Iterable[str]) -> dict[int, tuple[int, int]]:
    """Exact answers and samples per question index, from the screen's per_question.jsonl.

    Raises:
        SplitError: If an index appears twice.
    """
    found: dict[int, tuple[int, int]] = {}
    for line in lines:
        if not line.strip():
            continue
        row = json.loads(line)
        index = row["index"]
        if index in found:
            raise SplitError(f"index {index} appears twice in the screen")
        found[index] = (row["exact"], len(row["scores"]))
    return found


def screen_exact_rate(
    indices: Sequence[int], screen: Mapping[int, tuple[int, int]]
) -> float:
    """Share of all screen samples of these questions that were exact (0 to 1).

    Raises:
        SplitError: If a question has no screen result, or indices is empty.
    """
    if not indices:
        raise SplitError("no questions")
    missing = [index for index in indices if index not in screen]
    if missing:
        raise SplitError(f"no screen result for extra_info.index {missing[:5]}")
    exact = sum(screen[index][0] for index in indices)
    samples = sum(screen[index][1] for index in indices)
    return exact / samples
