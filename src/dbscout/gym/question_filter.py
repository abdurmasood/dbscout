"""Drops training questions the base model always or never answers right.

GRPO learns from a question only when its samples score differently. A question the
base model gets right in every sample, or in none, is likely to tie, so it costs a
batch slot and teaches nothing. Given each question's pass count (exact matches out
of n samples, measured with the base model), this keeps only 0 < passes < n.

Pure: no parquet, no SQL. Rows are matched by extra_info.index, unique in SkyRL's
and dbscout's training files. The pass-rate file is JSON Lines, one question each:

    {"index": 17, "passes": 3, "samples": 5}
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PassRateError(ValueError):
    """The pass-rate file is malformed or does not cover the training file."""


@dataclass(frozen=True)
class PassRate:
    """How often the base model answered one question right.

    Attributes:
        passes: Samples whose answer matched the correct result exactly.
        samples: Samples drawn.
    """

    passes: int
    samples: int

    def __post_init__(self) -> None:
        if self.samples < 1 or not 0 <= self.passes <= self.samples:
            raise PassRateError(f"impossible pass rate {self.passes}/{self.samples}")


@dataclass(frozen=True)
class FilterResult:
    """The kept rows, in input order, and how many of each kind were dropped."""

    kept: list[dict[str, Any]]
    all_right: int
    all_wrong: int


def read_pass_rates(lines: Iterable[str]) -> dict[int, PassRate]:
    """Parses a pass-rate file's lines into pass rates by extra_info.index.

    Raises:
        PassRateError: If a line lacks a field or an index appears twice.
    """
    rates: dict[int, PassRate] = {}
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        record = json.loads(line)
        try:
            index, rate = record["index"], PassRate(record["passes"], record["samples"])
        except KeyError as missing:
            raise PassRateError(f"line {number} has no {missing}") from missing
        if index in rates:
            raise PassRateError(f"line {number}: index {index} appears twice")
        rates[index] = rate
    return rates


def load_pass_rates(path: Path) -> dict[int, PassRate]:
    """Reads a pass-rate file; see read_pass_rates."""
    with path.open(encoding="utf-8") as lines:
        return read_pass_rates(lines)


def filter_questions(
    rows: Sequence[Mapping[str, Any]], rates: Mapping[int, PassRate]
) -> FilterResult:
    """Keeps the rows whose question the base model sometimes, not always, gets right.

    Args:
        rows: Training rows, each with extra_info.index.
        rates: Pass rates by extra_info.index; must cover every row.

    Returns:
        The kept rows and the dropped counts.

    Raises:
        PassRateError: If a row has no pass rate.
    """
    kept, all_right, all_wrong = [], 0, 0
    for row in rows:
        index = row["extra_info"]["index"]
        if index not in rates:
            raise PassRateError(f"no pass rate for extra_info.index {index}")
        rate = rates[index]
        if rate.passes == rate.samples:
            all_right += 1
        elif rate.passes == 0:
            all_wrong += 1
        else:
            kept.append(dict(row))
    return FilterResult(kept, all_right, all_wrong)
