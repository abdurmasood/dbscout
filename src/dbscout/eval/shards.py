"""Splits one eval across several machines and merges the parts back into one run.

Each shard is an ordinary `dbscout eval --questions <shard> --samples N` run on its
own pod. Splitting is round-robin over the question order, so every shard gets a
mix of databases and finishes in about the same time. Merging checks that the shards
ran with the same settings and that together they hold every expected episode
exactly once. Pure: no files, no parquet.
"""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from typing import Any, TypeVar

T = TypeVar("T")

# Manifest settings that differ between shards by design: each shard has its own
# questions file. Everything else must be identical.
PER_SHARD_SETTINGS = frozenset({"data_sha256", "questions"})


class ShardMergeError(ValueError):
    """The shards don't add up to one consistent run."""


def split_round_robin(items: Sequence[T], shards: int) -> list[list[T]]:
    """Deals items into `shards` lists, item i to shard i % shards, keeping order.

    Raises:
        ValueError: If shards is below 1 or above the number of items.
    """
    if not 1 <= shards <= len(items):
        raise ValueError(f"cannot split {len(items)} items into {shards} shards")
    return [list(items[start::shards]) for start in range(shards)]


def check_same_settings(configs: Sequence[Mapping[str, Any]]) -> None:
    """Checks that every shard's manifest config matches the first, per-shard keys aside.

    Raises:
        ShardMergeError: If there are no configs, or one differs from the first.
    """
    if not configs:
        raise ShardMergeError("no shards to merge")
    first = configs[0]
    for number, config in enumerate(configs[1:], start=1):
        changed = sorted(
            key
            for key in (first.keys() | config.keys()) - PER_SHARD_SETTINGS
            if first.get(key) != config.get(key)
        )
        if changed:
            raise ShardMergeError(f"shard {number} differs from shard 0 in: {changed}")


def merge_records(
    shards: Sequence[Sequence[dict[str, Any]]], expected_ids: Collection[str]
) -> list[dict[str, Any]]:
    """Concatenates the shards' records after checking they cover expected_ids exactly.

    Args:
        shards: Each shard's episode records, as in its episodes.jsonl.
        expected_ids: Every episode id the whole run should hold ("<id>#<k>").

    Returns:
        All records, shard by shard, in each shard's order.

    Raises:
        ShardMergeError: If an episode appears twice, is missing, or was not expected.
    """
    records = [record for shard in shards for record in shard]
    counts = Counter(record["example_id"] for record in records)
    repeated = sorted(id_ for id_, count in counts.items() if count > 1)
    missing = sorted(set(expected_ids) - counts.keys())
    unexpected = sorted(counts.keys() - set(expected_ids))
    problems = [
        f"{label}: {len(ids)} (e.g. {ids[:3]})"
        for label, ids in (
            ("repeated", repeated),
            ("missing", missing),
            ("unexpected", unexpected),
        )
        if ids
    ]
    if problems:
        raise ShardMergeError("; ".join(problems))
    return records
