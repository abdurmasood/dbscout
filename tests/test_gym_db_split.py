import pytest

from dbscout.gym.db_split import HeldoutRule, pick_heldout_databases, split_by_database
from dbscout.gym.repeat_split import SplitError


def rows_of(counts: dict[str, int]) -> list[str]:
    """One db_id per question, databases interleaved like a real question file."""
    remaining = dict(counts)
    rows = []
    while any(remaining.values()):
        for db in counts:
            if remaining[db]:
                rows.append(db)
                remaining[db] -= 1
    return rows


SMALL_RULE = HeldoutRule(
    databases=3, min_questions=5, max_questions=10, min_total=15, max_total=25
)
COUNTS = {f"db{i:02d}": 5 + i % 6 for i in range(20)} | {"huge": 50, "tiny": 2}


def test_no_held_out_database_has_a_training_row() -> None:
    db_ids = rows_of(COUNTS)

    result = split_by_database(db_ids, SMALL_RULE, seed=3)

    train_dbs = {db_ids[p] for p in result.train}
    heldout_dbs = {db_ids[p] for p in result.heldout}
    assert heldout_dbs == set(result.heldout_databases)
    assert not train_dbs & heldout_dbs


def test_every_row_lands_on_exactly_one_side_in_ascending_order() -> None:
    db_ids = rows_of(COUNTS)

    result = split_by_database(db_ids, SMALL_RULE, seed=3)

    assert sorted(result.train + result.heldout) == list(range(len(db_ids)))
    assert list(result.train) == sorted(result.train)
    assert list(result.heldout) == sorted(result.heldout)


def test_held_out_set_has_the_asked_databases_and_total() -> None:
    db_ids = rows_of(COUNTS)

    result = split_by_database(db_ids, SMALL_RULE, seed=3)

    assert len(result.heldout_databases) == 3
    assert 15 <= len(result.heldout) <= 25


def test_databases_outside_the_size_band_are_never_held_out() -> None:
    db_ids = rows_of(COUNTS)

    picked = {
        db
        for seed in range(50)
        for db in pick_heldout_databases(db_ids, SMALL_RULE, seed)
    }

    assert "huge" not in picked
    assert "tiny" not in picked


def test_same_seed_gives_the_same_databases_whatever_the_row_order() -> None:
    db_ids = rows_of(COUNTS)

    first = pick_heldout_databases(db_ids, SMALL_RULE, seed=11)
    second = pick_heldout_databases(list(reversed(db_ids)), SMALL_RULE, seed=11)

    assert first == second


def test_another_seed_gives_other_databases() -> None:
    db_ids = rows_of(COUNTS)

    first = pick_heldout_databases(db_ids, SMALL_RULE, seed=1)
    second = pick_heldout_databases(db_ids, SMALL_RULE, seed=2)

    assert first != second


def test_a_database_that_would_overshoot_the_total_is_skipped() -> None:
    rule = HeldoutRule(
        databases=2, min_questions=1, max_questions=20, min_total=10, max_total=12
    )
    db_ids = rows_of({"a": 6, "b": 6, "c": 20})

    picked = pick_heldout_databases(db_ids, rule, seed=0)

    assert set(picked) == {"a", "b"}


def test_too_few_eligible_databases_is_an_error() -> None:
    db_ids = rows_of({"a": 6, "b": 50})

    with pytest.raises(SplitError, match="1 eligible"):
        pick_heldout_databases(db_ids, SMALL_RULE, seed=0)


def test_a_total_under_the_minimum_is_an_error() -> None:
    rule = HeldoutRule(
        databases=2, min_questions=1, max_questions=10, min_total=30, max_total=40
    )
    db_ids = rows_of({"a": 5, "b": 5, "c": 5})

    with pytest.raises(SplitError, match="wanted 2 with 30-40"):
        pick_heldout_databases(db_ids, rule, seed=0)
