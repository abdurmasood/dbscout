"""Loads questions from a training parquet, as Examples with the rows' own prompts.

SkyRL's train.parquet and build_bird_train.py's files share one row format: the chat
messages training starts from (prompt), the database (data, db_id), the correct SQL
(reward_spec.ground_truth) and an index unique in the file (extra_info.index). The
prompt is used as it is, so an eval sees what training sees.
"""

import dataclasses
from collections.abc import Iterable
from itertools import islice
from pathlib import Path
from typing import Any

from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource, Example, Message


def examples_from_rows(
    rows: Iterable[dict[str, Any]], limit: int | None = None
) -> list[Example]:
    """Converts training rows to Examples, in row order.

    Args:
        rows: Rows with train.parquet's columns.
        limit: Convert only the first N rows.

    Returns:
        One Example per row, with id "<data>-<split>-<index>", e.g. bird-train-17.

    Raises:
        DatasetFormatError: If a row lacks a field or names an unknown data source.
    """
    return [_to_example(row) for row in islice(rows, limit)]


def load_questions(parquet: Path, limit: int | None = None) -> list[Example]:
    """Loads a training parquet's rows as Examples.

    Needs pyarrow, which dbscout does not depend on: run with `uv run --with pyarrow`.
    """
    import pyarrow.parquet as pq

    return examples_from_rows(pq.read_table(parquet).to_pylist(), limit)


def repeat_samples(examples: Iterable[Example], samples: int) -> list[Example]:
    """Repeats each example `samples` times, as "<id>#<k>" for k from 0.

    With one sample the examples keep their ids, so single-sample runs are unchanged.

    Raises:
        ValueError: If samples is below 1.
    """
    if samples < 1:
        raise ValueError(f"samples must be at least 1, got {samples}")
    if samples == 1:
        return list(examples)
    return [
        dataclasses.replace(example, id=f"{example.id}#{k}")
        for example in examples
        for k in range(samples)
    ]


def _to_example(row: dict[str, Any]) -> Example:
    try:
        info = row["extra_info"]
        data = row["data"]
        prompt = tuple(
            Message(role=message["role"], content=message["content"])
            for message in row["prompt"]
        )
        return Example(
            id=f"{data}-{info['split']}-{info['index']}",
            db_id=row["db_id"],
            data_source=DataSource(data),
            question=row["question"],
            gold_sql=row["reward_spec"]["ground_truth"],
            prompt=prompt,
            evidence=row.get("external_knowledge") or None,
        )
    except KeyError as missing:
        raise DatasetFormatError(f"row is missing field {missing}") from missing
    except ValueError as unknown:
        raise DatasetFormatError(f"unknown data source: {row['data']!r}") from unknown
