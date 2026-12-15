from pathlib import Path

import pytest

from dbscout.data.example import DataSource, Example
from dbscout.env.episode import Episode
from tests.conftest import TINY_DB_ID

COUNT_ORDERS = "SELECT COUNT(*) FROM orders"


def make_example(gold_sql: str = COUNT_ORDERS, db_id: str = TINY_DB_ID) -> Example:
    return Example(
        id="tiny-0",
        db_id=db_id,
        data_source=DataSource.SPIDER,
        question="How many orders are there?",
        gold_sql=gold_sql,
        prompt=(
            {"role": "system", "content": "You write SQL."},
            {"role": "user", "content": "How many orders are there?"},
        ),
    )


def test_reset_returns_the_example_prompt(spider_db_root: Path) -> None:
    example = make_example()
    episode = Episode(example, db_root=spider_db_root)

    assert episode.reset() == list(example.prompt)


def test_sql_action_returns_result_as_observation_and_continues(
    spider_db_root: Path,
) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(
        "<think>Check statuses.</think><sql>SELECT DISTINCT status FROM orders</sql>"
    )

    assert result.done is False
    assert result.reward == 0.0
    assert result.observation is not None
    assert "<observation>" in result.observation
    assert "CANCELED" in result.observation


def test_correct_solution_ends_episode_with_reward_one(spider_db_root: Path) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(
        f"<think>Count rows.</think><solution>{COUNT_ORDERS}</solution>"
    )

    assert result.done is True
    assert result.reward == 1.0
    assert result.observation is None


def test_wrong_solution_scores_zero(spider_db_root: Path) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(
        "<think>Count shipped.</think>"
        "<solution>SELECT COUNT(*) FROM orders WHERE status = 'SHIPPED'</solution>"
    )

    assert result.done is True
    assert result.reward == 0.0


def test_solution_without_think_block_scores_minus_one(spider_db_root: Path) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(f"<solution>{COUNT_ORDERS}</solution>")

    assert result.reward == -1.0


def test_episode_ends_when_max_turns_is_reached(spider_db_root: Path) -> None:
    episode = Episode(make_example(), db_root=spider_db_root, max_turns=2)
    episode.reset()

    first = episode.step("<think>Look.</think><sql>SELECT 1</sql>")
    second = episode.step("<think>Look again.</think><sql>SELECT 2</sql>")

    assert first.done is False
    assert second.done is True
    assert second.reward == -1.0


def test_raises_when_database_is_missing(spider_db_root: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Episode(make_example(db_id="does_not_exist"), db_root=spider_db_root)


def test_model_sql_cannot_create_files_with_attach(
    spider_db_root: Path, tmp_path: Path
) -> None:
    created = tmp_path / "created_by_model.db"
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(
        f"<think>t</think><sql>ATTACH DATABASE '{created}' AS other</sql>"
    )

    assert result.observation is not None
    assert "not authorized" in result.observation
    assert not created.exists()


def test_model_solution_cannot_create_files_with_attach(
    spider_db_root: Path, tmp_path: Path
) -> None:
    created = tmp_path / "created_by_solution.db"
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(
        f"<think>t</think><solution>ATTACH DATABASE '{created}' AS x</solution>"
    )

    assert result.reward == 0.0
    assert not created.exists()


def test_read_only_patch_leaves_skyrl_observation_text_unchanged(
    spider_db_root: Path,
) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)
    episode.reset()

    result = episode.step(f"<think>t</think><sql>{COUNT_ORDERS}</sql>")

    assert result.observation == (
        "\n\n<observation> 0\n 5\n"
        "<reminder>You have 4 turns left to complete the task.</reminder>"
        "</observation>\n\n"
    )


def test_answer_matches_when_results_equal_the_correct_results(
    spider_db_root: Path,
) -> None:
    episode = Episode(make_example(), db_root=spider_db_root)

    assert episode.answer_matches("SELECT COUNT(id) FROM orders") is True
    assert episode.answer_matches("SELECT COUNT(*) FROM orders WHERE id > 1") is False
    assert episode.answer_matches("SELECT nonsense FROM nowhere") is False


@pytest.mark.parametrize(
    ("transcript", "expected"),
    [
        (f"<think>t</think><solution>{COUNT_ORDERS}</solution>", True),
        (f"<solution>{COUNT_ORDERS}</solution>", False),
        ("<think>t</think><sql>SELECT 1</sql>", False),
    ],
)
def test_format_ok_applies_skyrls_format_rules(transcript: str, expected: bool) -> None:
    assert Episode.format_ok(transcript) is expected


def test_result_rows_runs_sql_as_the_grader_does(spider_db_root: Path) -> None:
    episode = Episode(make_example(), spider_db_root)

    assert episode.result_rows(COUNT_ORDERS) == frozenset({(5,)})
    assert episode.result_rows("SELECT id FROM orders WHERE id > 99") == frozenset()
    assert episode.result_rows("SELECT nope FROM orders") is None


def test_result_rows_does_not_use_the_correct_sql(spider_db_root: Path) -> None:
    episode = Episode(make_example(gold_sql="SELECT broken"), spider_db_root)

    assert episode.result_rows(COUNT_ORDERS) == frozenset({(5,)})
