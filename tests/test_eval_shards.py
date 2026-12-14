import pytest

from dbscout.eval.shards import (
    ShardMergeError,
    check_same_settings,
    merge_records,
    split_round_robin,
)


def record(example_id: str) -> dict[str, object]:
    return {"example_id": example_id, "reward": 1.0}


def test_round_robin_deals_every_item_once_in_order() -> None:
    items = list(range(10))

    shards = split_round_robin(items, 3)

    assert shards == [[0, 3, 6, 9], [1, 4, 7], [2, 5, 8]]


def test_round_robin_shard_sizes_differ_by_at_most_one() -> None:
    shards = split_round_robin(list(range(8318)), 8)

    sizes = [len(shard) for shard in shards]

    assert max(sizes) - min(sizes) <= 1
    assert sum(sizes) == 8318


@pytest.mark.parametrize("shards", [0, 4])
def test_round_robin_rejects_impossible_shard_counts(shards: int) -> None:
    with pytest.raises(ValueError, match="cannot split"):
        split_round_robin([1, 2, 3], shards)


def test_shards_may_differ_only_in_their_questions_file() -> None:
    base = {"model": "Qwen/Qwen3-4B", "samples": 5, "max_turns": 6}
    configs = [
        base | {"questions": "/root/shard-0.parquet", "data_sha256": {"a": "1"}},
        base | {"questions": "/root/shard-1.parquet", "data_sha256": {"b": "2"}},
    ]

    check_same_settings(configs)


def test_shards_with_different_sampling_are_rejected() -> None:
    configs = [{"samples": 5, "max_turns": 6}, {"samples": 5, "max_turns": 5}]

    with pytest.raises(ShardMergeError, match="max_turns"):
        check_same_settings(configs)


def test_merging_no_shards_is_rejected() -> None:
    with pytest.raises(ShardMergeError, match="no shards"):
        check_same_settings([])


def test_merge_keeps_every_record_shard_by_shard() -> None:
    shards = [[record("q-1#0"), record("q-1#1")], [record("q-2#0"), record("q-2#1")]]

    merged = merge_records(shards, {"q-1#0", "q-1#1", "q-2#0", "q-2#1"})

    assert [r["example_id"] for r in merged] == ["q-1#0", "q-1#1", "q-2#0", "q-2#1"]


def test_merge_rejects_an_episode_recorded_by_two_shards() -> None:
    shards = [[record("q-1#0")], [record("q-1#0")]]

    with pytest.raises(ShardMergeError, match="repeated: 1"):
        merge_records(shards, {"q-1#0"})


def test_merge_rejects_a_missing_episode() -> None:
    with pytest.raises(ShardMergeError, match="missing: 1"):
        merge_records([[record("q-1#0")]], {"q-1#0", "q-1#1"})


def test_merge_rejects_an_episode_nobody_asked_for() -> None:
    with pytest.raises(ShardMergeError, match="unexpected: 1"):
        merge_records([[record("q-1#0"), record("q-9#0")]], {"q-1#0"})
