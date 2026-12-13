"""One agent episode, run through SkyRL's text2sql environment.

We wrap SkyRL's environment instead of reimplementing it so evaluation sees exactly
what training sees: the same tags, observation text, turn limit and reward.
"""

from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig
from skyrl_gym.envs.sql.env import SQLEnv

from dbscout.data.example import Example, Message

DEFAULT_MAX_TURNS = 5  # SkyRL's own default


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
