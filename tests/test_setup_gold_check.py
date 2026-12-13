from pathlib import Path

from dbscout.data.databases import build_bird_dev_root
from dbscout.data.example import DataSource, Example
from dbscout.setup.gold_check import (
    EXPECTED_QUESTION_COUNT,
    GoldScore,
    judge,
    score_gold_sql,
)
from tests.conftest import create_orders_db

SLOW_IDS = ("bird-dev-518", "bird-dev-701")


def baseline_scores() -> list[GoldScore]:
    """Scores exactly like ours: 1.0 except the two slow questions."""
    return [
        GoldScore(
            f"bird-dev-{index}", 0.0 if f"bird-dev-{index}" in SLOW_IDS else 1.0, 0.1
        )
        for index in range(EXPECTED_QUESTION_COUNT)
    ]


def replace(scores: list[GoldScore], example_id: str, reward: float) -> None:
    index = next(i for i, score in enumerate(scores) if score.example_id == example_id)
    scores[index] = GoldScore(example_id, reward, 0.1)


def test_baseline_scores_pass() -> None:
    verdict = judge(baseline_scores())

    assert verdict.passed
    assert (
        verdict.lines[0]
        == "1,532 of 1,534 questions scored 1.0 (expected 1,532 of 1,534)"
    )
    assert verdict.lines[-1] == "PASS: setup matches the baseline"


def test_any_other_question_below_one_fails() -> None:
    scores = baseline_scores()
    replace(scores, "bird-dev-3", 0.0)

    verdict = judge(scores)

    assert not verdict.passed
    assert "bird-dev-3 scored 0.0" in verdict.lines[-1]


def test_wrong_question_count_fails() -> None:
    verdict = judge(baseline_scores()[:100])

    assert not verdict.passed
    assert verdict.lines[-1].startswith("FAIL")


def test_slow_questions_scoring_on_a_faster_machine_still_pass() -> None:
    scores = baseline_scores()
    replace(scores, "bird-dev-518", 1.0)

    assert judge(scores).passed


def test_scores_correct_sql_as_one(tmp_path: Path) -> None:
    create_orders_db(tmp_path / "dev_databases" / "shop" / "shop.sqlite")
    db_root = build_bird_dev_root(tmp_path / "dev_databases", tmp_path / "root")
    examples = [
        Example(
            id=f"bird-dev-{index}",
            db_id="shop",
            data_source=DataSource.BIRD,
            question="How many orders?",
            gold_sql=sql,
            prompt=({"role": "user", "content": "How many orders?"},),
        )
        for index, sql in enumerate(
            ["SELECT COUNT(*) FROM orders", "SELECT * FROM no_such_table"]
        )
    ]

    scores = score_gold_sql(examples, db_root, workers=2)

    assert [(score.example_id, score.reward) for score in scores] == [
        ("bird-dev-0", 1.0),
        ("bird-dev-1", 0.0),
    ]
