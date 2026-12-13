"""Runs one question through the model and SkyRL's environment.

Matches SkyRL's text-to-SQL generation (use_conversation_multi_turn=false): the whole
exchange is one growing assistant message. Each model turn and each observation is
appended to the transcript, and the model continues from the end.
"""

import dataclasses
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dbscout.data.example import Example, Message
from dbscout.env.episode import DEFAULT_MAX_TURNS, Episode
from dbscout.model_client import CompletionModel, SamplingParams

_SOLUTION = re.compile(r"<solution>(.*?)</solution>", re.DOTALL)
_STOP_TAGS = ("sql", "solution")


@dataclass(frozen=True)
class RunConfig:
    """Settings shared by every episode in a run.

    Attributes:
        db_root: Folder laid out the way SkyRL expects.
        sampling: Generation settings; defaults are SkyRL's.
        max_turns: Model turns per question.
    """

    db_root: Path
    sampling: SamplingParams = field(default_factory=SamplingParams)
    max_turns: int = DEFAULT_MAX_TURNS


@dataclass(frozen=True)
class EpisodeRecord:
    """The outcome of one question; one line in a run's episodes.jsonl.

    Attributes:
        example_id: Which question.
        reward: 1.0 correct, 0.0 wrong, -1.0 bad format.
        turns: Model turns used.
        tool_calls: SQL calls the environment actually ran.
        final_sql: SQL from the <solution> block, or None if there was none.
        answer_correct: final_sql returns the correct results, ignoring format.
        format_ok: The transcript follows SkyRL's tag rules.
        transcript: Everything the model wrote, plus the observations.
    """

    example_id: str
    reward: float
    turns: int
    tool_calls: int
    final_sql: str | None
    answer_correct: bool
    format_ok: bool
    transcript: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


class EpisodeRunner:
    """Runs questions one at a time against a model."""

    def __init__(
        self,
        model: CompletionModel,
        render_prompt: Callable[[list[Message]], str],
        config: RunConfig,
    ) -> None:
        """Creates a runner.

        Args:
            model: Continues prompt text.
            render_prompt: Turns chat messages into prompt text, normally the
                model's chat template with the assistant turn opened.
            config: Settings for every episode.
        """
        self._model = model
        self._render_prompt = render_prompt
        self._config = config

    def run(self, example: Example) -> EpisodeRecord:
        """Runs one question until the model answers or runs out of turns."""
        episode = Episode(example, self._config.db_root, self._config.max_turns)
        prompt = self._render_prompt(episode.reset())
        transcript, turns, tool_calls = "", 0, 0

        while True:
            completion = self._model.complete(
                prompt + transcript, self._config.sampling
            )
            action = _restore_stop_tag(completion.text)
            result = episode.step(action)
            transcript += action
            turns += 1
            if result.done or result.observation is None:
                break
            tool_calls += 1
            transcript += result.observation

        final_sql = _final_sql(action)
        return EpisodeRecord(
            example_id=example.id,
            reward=result.reward,
            turns=turns,
            tool_calls=tool_calls,
            final_sql=final_sql,
            answer_correct=final_sql is not None and episode.answer_matches(final_sql),
            format_ok=Episode.format_ok(transcript),
            transcript=transcript,
        )


def _restore_stop_tag(text: str) -> str:
    # OpenAI-style servers cut off the stop string; SkyRL's parser needs it.
    for tag in _STOP_TAGS:
        if text.count(f"<{tag}>") > text.count(f"</{tag}>"):
            return text + f"</{tag}>"
    return text


def _final_sql(action: str) -> str | None:
    match = _SOLUTION.search(action)
    return match.group(1).strip() if match else None
