import sqlite3
from pathlib import Path

import pytest
import skyrl_gym
from omegaconf import DictConfig
from skyrl_gym.envs import deregister, register
from skyrl_gym.envs.sql.env import SQLEnv
from skyrl_gym.metrics import aggregate_for_environment

from dbscout.gym.env import ENV_ID, DbscoutSqlEnv, EnvEntryPoint
from dbscout.gym.replay import replay, same_observation, split_transcript
from dbscout.gym.scoring import Outcome
from dbscout.gym.settings import GymSettings
from tests.conftest import TINY_DB_ID

COUNT_SHIPPED = "SELECT COUNT(*) FROM orders WHERE status = 'SHIPPED'"
SHIPPED_IDS = "SELECT id FROM orders WHERE status = 'SHIPPED'"
EXPLORE = "<think>Check statuses.</think><sql>SELECT DISTINCT status FROM orders</sql>"


def extras(gold_sql: str = COUNT_SHIPPED, max_turns: int = 6) -> dict:
    return {
        "db_id": TINY_DB_ID,
        "data": "spider",
        "reward_spec": {"ground_truth": gold_sql},
        "max_turns": max_turns,
    }


def make_env(db_root: Path, waste_penalty: float = 0.0, **row: object) -> DbscoutSqlEnv:
    return DbscoutSqlEnv(GymSettings(str(db_root), waste_penalty), extras(**row))


def solution(sql: str) -> str:
    return f"<think>Done.</think><solution>{sql}</solution>"


def test_observation_is_exactly_skyrl_gyms(spider_db_root: Path) -> None:
    ours = make_env(spider_db_root)
    theirs = SQLEnv(DictConfig({"db_path": str(spider_db_root)}), extras())

    observation = ours.step(EXPLORE)["observations"]

    assert observation == theirs.step(EXPLORE)["observations"]
    assert "<reminder>You have 5 turns left" in observation[0]["content"]


def test_exploring_then_answering_right_scores_one(spider_db_root: Path) -> None:
    env = make_env(spider_db_root)

    env.step(EXPLORE)
    output = env.step(solution(COUNT_SHIPPED))

    assert (output["done"], output["reward"]) == (True, 1.0)
    assert env.get_metrics()["queries"] == 1


def test_missing_think_after_an_observation_keeps_a_right_answer(
    spider_db_root: Path,
) -> None:
    ours = make_env(spider_db_root)
    theirs = SQLEnv(DictConfig({"db_path": str(spider_db_root)}), extras())
    bare_answer = f"<solution>{COUNT_SHIPPED}</solution>"

    for env in (ours, theirs):
        env.step(EXPLORE)

    assert ours.step(bare_answer)["reward"] == 1.0
    assert theirs.step(bare_answer)["reward"] == -1.0


def test_answer_sharing_some_rows_scores_a_near_miss(spider_db_root: Path) -> None:
    env = make_env(spider_db_root, gold_sql=SHIPPED_IDS)

    output = env.step(solution("SELECT id FROM orders WHERE id <= 3"))

    # 2 of 3 answer rows right, 2 of 3 correct rows found: F1 = 2/3
    assert output["reward"] == pytest.approx(0.5 * 2 / 3)
    assert env.get_metrics()["outcome_near_miss"] == 1.0


def test_running_out_of_turns_without_an_answer_scores_minus_one(
    spider_db_root: Path,
) -> None:
    env = make_env(spider_db_root, max_turns=2)

    env.step(EXPLORE)
    output = env.step("<think>More.</think><sql>SELECT 1</sql>")

    assert (output["done"], output["reward"]) == (True, -1.0)
    assert env.get_metrics()["outcome_no_answer"] == 1.0
    assert env.get_metrics()["queries"] == 1  # the last turn's SQL never runs


def test_a_turn_without_sql_or_solution_gets_skyrl_gyms_hint(
    spider_db_root: Path,
) -> None:
    env = make_env(spider_db_root)

    output = env.step("<think>Hmm.</think>")

    assert "Your previous action is invalid" in output["observations"][0]["content"]
    assert output["reward"] == 0.0


def test_repeated_query_is_counted_and_free_by_default(spider_db_root: Path) -> None:
    env = make_env(spider_db_root)

    env.step(EXPLORE)
    env.step(EXPLORE)
    output = env.step(solution(COUNT_SHIPPED))

    assert output["reward"] == 1.0
    assert env.get_metrics()["repeated_queries"] == 1


def test_repeated_query_costs_the_waste_penalty_when_on(spider_db_root: Path) -> None:
    env = make_env(spider_db_root, waste_penalty=0.05)

    env.step(EXPLORE)
    env.step(EXPLORE)
    output = env.step(solution(COUNT_SHIPPED))

    assert output["reward"] == pytest.approx(0.95)


def test_timed_out_query_is_counted_as_waste(
    spider_db_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = make_env(spider_db_root)
    timeout = (
        "\n\n<observation>SQL Timeout:\nSELECT 1\n<reminder>r</reminder></observation>"
    )
    monkeypatch.setattr(env, "_execute_tool", lambda *_: timeout)

    env.step("<think>a</think><sql>SELECT 1</sql>")
    env.step(solution(COUNT_SHIPPED))

    assert env.get_metrics()["timed_out_queries"] == 1
    assert env.get_metrics()["wasted_queries"] == 1


def test_exploration_cannot_write_to_the_database(spider_db_root: Path) -> None:
    env = make_env(spider_db_root)
    db_file = spider_db_root / "spider" / "database" / TINY_DB_ID / "tiny.sqlite"

    output = env.step("<think>a</think><sql>DELETE FROM orders</sql>")

    assert "Error executing SQL" in output["observations"][0]["content"]
    with sqlite3.connect(db_file) as connection:
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone() == (5,)
    connection.close()


def test_metrics_are_empty_until_the_episode_ends(spider_db_root: Path) -> None:
    env = make_env(spider_db_root)

    env.step(EXPLORE)

    assert env.get_metrics() == {}


def test_skyrl_gym_make_builds_the_env_with_bound_settings(
    spider_db_root: Path,
) -> None:
    settings = GymSettings(str(spider_db_root))
    register(id=ENV_ID, entry_point=EnvEntryPoint(settings))
    try:
        env = skyrl_gym.make(ENV_ID, env_config={}, extras=extras())
    finally:
        deregister(ENV_ID)

    assert isinstance(env, DbscoutSqlEnv)
    assert env.step(solution(COUNT_SHIPPED))["reward"] == 1.0


def test_skyrl_gym_averages_the_registered_envs_rollout_metrics(
    spider_db_root: Path,
) -> None:
    # SkyRL's generator calls this after every rollout, the step-0 eval included.
    env = DbscoutSqlEnv(GymSettings(str(spider_db_root)), extras())
    env.step(solution(COUNT_SHIPPED))
    episode = env.get_metrics()
    register(id=ENV_ID, entry_point=EnvEntryPoint(GymSettings(str(spider_db_root))))
    try:
        averaged = aggregate_for_environment(ENV_ID, [episode, episode])
    finally:
        deregister(ENV_ID)

    assert averaged["outcome_exact"] == 1.0


def test_replay_of_a_skyrl_gym_episode_matches_and_rescores(
    spider_db_root: Path,
) -> None:
    theirs = SQLEnv(DictConfig({"db_path": str(spider_db_root)}), extras())
    turns = [EXPLORE, f"<solution>{COUNT_SHIPPED}</solution>"]
    transcript = turns[0] + theirs.step(turns[0])["observations"][0]["content"]
    transcript += turns[1]

    replayed = replay(transcript, extras(), GymSettings(str(spider_db_root)))

    assert split_transcript(transcript)[0] == turns
    assert replayed.observations_match
    assert replayed.result.score.outcome is Outcome.EXACT


def test_observations_compare_rows_in_any_order() -> None:
    first = "\n\n<observation> 0\n a\n b\n<reminder>r</reminder></observation>\n\n"
    second = "\n\n<observation> 0\n b\n a\n<reminder>r</reminder></observation>\n\n"

    assert same_observation(first, second)
    assert not same_observation(first, first.replace(" b", " c"))


def test_split_skips_an_observation_the_model_quotes_in_its_thinking() -> None:
    observation = (
        "\n\n<observation> 0\n81\n<reminder>You have 4 turns left to complete "
        "the task.</reminder></observation>\n\n"
    )
    first = "<think>a</think><sql>SELECT 81</sql>"
    second = f"<think>It said:{observation}so</think><solution>SELECT 81</solution>"

    turns, observations = split_transcript(first + observation + second)

    assert (turns, observations) == ([first, second], [observation])
