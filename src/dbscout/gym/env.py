"""dbscout's text-to-SQL environment for SkyRL, a drop-in for skyrl-gym's text2sql.

Everything the model sees is skyrl-gym 0.4.0's SQLEnv, which this class extends:
the database file each row names, the <sql> tool and its observation text (rows
de-duplicated, cut to 50 when over 9,000 characters, a turns-left reminder), the
5 s limit per query, the turn limit, and the end of the episode at the first turn
with <solution>...</solution> or at the last turn. Only the reward differs:

    exact match                     1.0
    near miss (shares rows)         0 to 0.5 (scoring.near_miss)
    valid SQL, wrong or no rows     0.0
    SQL error or over 30 s          0.0
    broken format, no <solution>    -1.0

Exploring is free, a missing <think> after an observation is no longer an error,
and an optional, small waste penalty (waste.py) is off by default. Running out of
turns without a <solution> scores -1, as in skyrl-gym, whose last turn's <sql> is
never run.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from skyrl_gym.envs.base_text_env import BaseTextEnvStepOutput
from skyrl_gym.envs.sql.env import SQLEnv
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.gym.answer import read_answer
from dbscout.gym.scoring import FORMAT_SCORE, Outcome, Row, Score, score_rows
from dbscout.gym.settings import GymSettings
from dbscout.gym.waste import WasteLog, apply_waste_penalty

ENV_ID = "dbscout_sql"
GRADING_TIMEOUT_S = 30  # skyrl-gym's calculate_reward_single default
# How skyrl-gym's SQL tool reports a query stopped at its 5 s limit (tools/sql.py).
_TIMEOUT_OBSERVATION = "<observation>SQL Timeout:"


@dataclass(frozen=True)
class EpisodeScore:
    """How a finished episode was scored.

    Attributes:
        score: The answer's outcome and score before any waste penalty.
        reward: What the trainer receives.
        waste: The episode's exploration queries.
    """

    score: Score
    reward: float
    waste: WasteLog


def create_env(
    settings: GymSettings, env_config: Any, extras: dict[str, Any]
) -> "DbscoutSqlEnv":
    """Builds the env the way skyrl_gym.make calls an entry point.

    SkyRL passes env_config from environment.skyrl_gym.<env_class>, which its strict
    config cannot hold for a new env class; the settings are bound at registration
    (skyrl_entrypoint.py) instead, and env_config is ignored.
    """
    del env_config
    return DbscoutSqlEnv(settings, extras)


class DbscoutSqlEnv(SQLEnv):
    """One text-to-SQL episode with dbscout's reward."""

    def __init__(self, settings: GymSettings, extras: Mapping[str, Any]) -> None:
        """Opens nothing yet; finds the row's database file.

        Args:
            settings: Database root and waste penalty.
            extras: The training row, as SkyRL passes it: db_id, data,
                reward_spec.ground_truth, and max_turns from the generator.

        Raises:
            FileNotFoundError: If the row's database file does not exist.
            NotImplementedError: If data is not synsql, spider or bird.
        """
        super().__init__(settings, extras=dict(extras))
        self._settings = settings
        self._model_turns: list[str] = []
        self._waste = WasteLog()
        self.result: EpisodeScore | None = None

    def step(self, action: str) -> BaseTextEnvStepOutput:
        """Runs one model turn: a query to explore, or the end of the episode."""
        self.turns += 1
        self.chat_history.append({"role": "assistant", "content": action})
        self._model_turns.append(action)
        if self._is_done(action):
            reward = self._finish().reward
            return BaseTextEnvStepOutput(
                observations=[], reward=reward, done=True, metadata={}
            )

        tool_group, tool_name, tool_input = self._parse_action(action)
        observation = self._execute_tool(tool_group, tool_name, tool_input)
        sql = tool_input[1]
        if sql is not None:
            timed_out = observation.lstrip().startswith(_TIMEOUT_OBSERVATION)
            self._waste.record(sql, timed_out)
        message = {"role": "user", "content": observation}
        self.chat_history.append(message)
        metadata = {
            "tool_group": tool_group,
            "tool_name": tool_name,
            "tool_input": tool_input,
        }
        return BaseTextEnvStepOutput(
            observations=[message], reward=0.0, done=False, metadata=metadata
        )

    def get_metrics(self) -> dict[str, Any]:
        """Per-episode numbers SkyRL averages and logs as environment/<key>."""
        if self.result is None:
            return {}
        outcome = self.result.score.outcome
        metrics: dict[str, Any] = {
            f"outcome_{each.value}": float(each is outcome) for each in Outcome
        }
        near_miss = outcome is Outcome.NEAR_MISS
        metrics["near_miss_score"] = self.result.score.value if near_miss else 0.0
        metrics["queries"] = self._waste.queries
        metrics["repeated_queries"] = self._waste.repeats
        metrics["timed_out_queries"] = self._waste.timeouts
        metrics["wasted_queries"] = self._waste.wasted
        return metrics

    def _finish(self) -> EpisodeScore:
        answer = read_answer(self._model_turns)
        if answer.problem is not None:
            score = Score(answer.problem, FORMAT_SCORE)
        else:
            assert answer.sql is not None  # read_answer sets one of the two
            score = score_rows(self._rows(answer.sql), self._rows(self.gold_sql))
        reward = apply_waste_penalty(
            score.value, self._waste.wasted, self._settings.waste_penalty
        )
        self.result = EpisodeScore(score, reward, self._waste)
        return self.result

    def _rows(self, sql: str) -> frozenset[Row] | None:
        # skyrl-gym's own grading executor: frozenset of rows, None on any error or
        # past the time limit.
        _, _, rows, _, _ = execute_sql_wrapper_single(
            self.db_file, sql, GRADING_TIMEOUT_S, ""
        )
        return rows


@dataclass(frozen=True)
class EnvEntryPoint:
    """The entry point skyrl_entrypoint.py registers: create_env with bound settings.

    skyrl_gym uses an entry point twice: it calls it to build each env (make), and
    it calls its aggregate_metrics after every rollout (aggregate_for_environment
    in skyrl_gym/metrics.py). A bare functools.partial has no aggregate_metrics,
    so SkyRL's first rollout, the step-0 eval, failed with one.
    """

    settings: GymSettings

    def __call__(self, env_config: Any, extras: dict[str, Any]) -> DbscoutSqlEnv:
        return create_env(self.settings, env_config, extras)

    @staticmethod
    def aggregate_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
        return DbscoutSqlEnv.aggregate_metrics(metrics)
