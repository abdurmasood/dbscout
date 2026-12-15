"""One agent episode, run through SkyRL's text2sql environment.

We wrap SkyRL's environment instead of reimplementing it so evaluation sees exactly
what training sees: the same tags, observation text, turn limit and reward.
"""

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import skyrl_gym.envs.sql.utils as skyrl_reward
import skyrl_gym.tools.sql as skyrl_tool
from omegaconf import DictConfig
from skyrl_gym.envs.sql.env import SQLEnv
from skyrl_gym.envs.sql.utils import (
    calculate_reward_single,
    execute_sql_wrapper_single,
    verify_format_and_extract,
)

from dbscout.data.example import Example, Message
from dbscout.env.sql_tool import connect_read_only

DEFAULT_MAX_TURNS = 5  # SkyRL's own default
GRADING_TIMEOUT_S = 30  # SkyRL's calculate_reward_single default


class _ReadOnlySqlite3:
    """Stands in for the sqlite3 module inside SkyRL.

    SkyRL opens plain writable connections, both to run the model's exploration SQL
    (tools/sql.py) and to grade its final answer (envs/sql/utils.py). Model SQL
    reaches both, and ATTACH there creates files anywhere the process can write.
    This makes every connection SkyRL opens read-only and authorizer-checked. Query
    results are unchanged; only statements that could write now fail.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(sqlite3, name)

    @staticmethod
    def connect(
        database: str, *_args: Any, check_same_thread: bool = True, **_kwargs: Any
    ) -> sqlite3.Connection:
        return connect_read_only(Path(database), check_same_thread=check_same_thread)


# Applied once at import. Safe because skyrl-gym is pinned to 0.4.0; recheck these
# two modules' use of sqlite3.connect before changing that pin.
skyrl_tool.sqlite3 = _ReadOnlySqlite3()
skyrl_reward.sqlite3 = _ReadOnlySqlite3()


@dataclass(frozen=True)
class StepResult:
    """What the environment returns after one model turn.

    Attributes:
        observation: Text to send back to the model, or None when the episode ended.
        done: Whether the episode is over (a solution was given or turns ran out).
        reward: 1.0 correct, 0.0 wrong, -1.0 bad format; 0.0 on non-final turns.
    """

    observation: str | None
    done: bool
    reward: float


class Episode:
    """Runs one example through SkyRL's text2sql environment."""

    def __init__(
        self, example: Example, db_root: Path, max_turns: int = DEFAULT_MAX_TURNS
    ) -> None:
        """Creates the environment for one example.

        Args:
            example: The question to answer.
            db_root: Folder laid out the way SkyRL expects, e.g.
                <db_root>/spider/database/<db_id>/<db_id>.sqlite.
            max_turns: Model turns before the episode ends.

        Raises:
            FileNotFoundError: If the example's database is not under db_root.
        """
        self._example = example
        self._env = SQLEnv(
            DictConfig({"db_path": str(db_root)}),
            extras={
                "db_id": example.db_id,
                "data": example.data_source.value,
                "reward_spec": {"ground_truth": example.gold_sql},
                "max_turns": max_turns,
            },
        )

    def reset(self) -> list[Message]:
        """Returns the chat messages the model starts from."""
        prompt, _ = self._env.init(list(self._example.prompt))
        return prompt

    def step(self, model_output: str) -> StepResult:
        """Feeds one model turn to the environment."""
        output = self._env.step(model_output)
        observations = output["observations"]
        return StepResult(
            observation=observations[0]["content"] if observations else None,
            done=output["done"],
            reward=float(output["reward"]),
        )

    def answer_matches(self, sql: str) -> bool:
        """Whether sql returns the same results as the correct SQL, ignoring format.

        Uses SkyRL's own grader on a minimal well-formed answer, so the comparison
        rules (row order ignored, column order kept, 30 s limit) match SkyRL's score.
        """
        well_formed = f"<think>.</think><solution>{sql}</solution>"
        reward = calculate_reward_single(
            well_formed, self._example.gold_sql, self._env.db_file
        )
        return reward == 1.0

    def result_rows(self, sql: str) -> frozenset | None:
        """The rows sql returns, run the way SkyRL's grader runs an answer.

        Never reads the correct SQL: this is what a vote among answers may see.
        Same format check, connection and 30 s limit as answer_matches.

        Returns:
            The rows as a set of tuples, or None if sql fails SkyRL's tag check,
            errors or times out.
        """
        well_formed = f"<think>.</think><solution>{sql}</solution>"
        is_valid, _, extracted, _ = verify_format_and_extract(well_formed)
        if not is_valid:
            return None
        _, _, rows, _, _ = execute_sql_wrapper_single(
            self._env.db_file, extracted, GRADING_TIMEOUT_S, well_formed
        )
        return rows

    @staticmethod
    def format_ok(transcript: str) -> bool:
        """Whether transcript follows SkyRL's tag rules (<think>, one <solution>...)."""
        is_valid, *_ = verify_format_and_extract(transcript)
        return bool(is_valid)
