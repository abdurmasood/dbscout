"""Runs one question through the model and SkyRL's environment.

Matches SkyRL's text-to-SQL generation: each model turn and each observation is
appended to the prompt, laid out as TurnFormatter says, and the model continues from
the end. The transcript SkyRL scores is the turns and observations joined, whatever
the layout (skyrl_gym SQLEnv._get_reward).
"""

import dataclasses
import re
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from dbscout.data.example import Example
from dbscout.env.episode import DEFAULT_MAX_TURNS, Episode
from dbscout.eval.pick import FROZEN_BACKUP, Rule, pick_by_rows
from dbscout.eval.run_dir import RunDir
from dbscout.eval.turns import TurnFormatter
from dbscout.model_client import CompletionModel, SamplingParams

_SOLUTION = re.compile(r"<solution>(.*?)</solution>", re.DOTALL)
_STOP_TAGS = ("sql", "solution")
# How SkyRL's SQL tool reports a failed or timed-out query (skyrl_gym tools/sql.py).
_SQL_ERROR_PREFIXES = ("<observation>Error executing SQL", "<observation>SQL Timeout")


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
        difficulty: The dataset's difficulty label, if any.
        reward: 1.0 correct, 0.0 wrong, -1.0 bad format.
        turns: Model turns used.
        tool_calls: SQL calls the environment actually ran.
        sql_errors: Of those, how many returned an error or timed out.
        length_limited_turns: Model turns cut at the sampling token limit.
        final_sql: SQL from the <solution> block, or None if there was none.
        answer_correct: final_sql returns the correct results, ignoring format.
        format_ok: The transcript follows SkyRL's tag rules.
        transcript: Everything the model wrote, plus the observations.
        seconds: Wall-clock time for the question.
    """

    example_id: str
    difficulty: str | None
    reward: float
    turns: int
    tool_calls: int
    sql_errors: int
    length_limited_turns: int
    final_sql: str | None
    answer_correct: bool
    format_ok: bool
    transcript: str
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class VotedRecord(EpisodeRecord):
    """A question answered several times, keeping the answer the vote picked.

    The fields shared with EpisodeRecord are the picked attempt's, except seconds,
    which is the sum over every attempt.

    Attributes:
        picked: Index of the attempt whose answer this is. When no attempt
            returned rows, the first attempt.
        attempt_rows: Rows each attempt's final SQL returned when re-run for the
            vote; None for an error or no answer.
        attempts: Every attempt's own record, in attempt order.
    """

    picked: int
    attempt_rows: tuple[int | None, ...]
    attempts: tuple[dict[str, Any], ...]


class QuestionRunner(Protocol):
    """Answers one question and returns its record."""

    def run(self, example: Example) -> EpisodeRecord: ...


class EpisodeRunner:
    """Runs questions against a model; thread-safe if the model is."""

    def __init__(
        self,
        model: CompletionModel,
        turns: TurnFormatter,
        config: RunConfig,
    ) -> None:
        """Creates a runner.

        Args:
            model: Continues prompt text.
            turns: Lays out the opening messages, model turns and observations.
            config: Settings for every episode.
        """
        self._model = model
        self._turns = turns
        self._config = config

    def run(self, example: Example) -> EpisodeRecord:
        """Runs one question until the model answers or runs out of turns."""
        started = time.monotonic()
        episode = Episode(example, self._config.db_root, self._config.max_turns)
        prompt = self._turns.first_prompt(episode.reset())
        transcript, turns, tool_calls, sql_errors, length_limited = "", 0, 0, 0, 0

        while True:
            completion = self._model.complete(prompt, self._config.sampling)
            action = _restore_stop_tag(completion.text)
            result = episode.step(action)
            transcript += action
            prompt += action
            turns += 1
            length_limited += completion.finish_reason == "length"
            if result.done or result.observation is None:
                break
            tool_calls += 1
            sql_errors += result.observation.lstrip().startswith(_SQL_ERROR_PREFIXES)
            transcript += result.observation
            prompt += self._turns.after_turn(
                result.observation, turn_finished=completion.finish_reason != "length"
            )

        final_sql = _final_sql(action)
        return EpisodeRecord(
            example_id=example.id,
            difficulty=example.difficulty,
            reward=result.reward,
            turns=turns,
            tool_calls=tool_calls,
            sql_errors=sql_errors,
            length_limited_turns=length_limited,
            final_sql=final_sql,
            answer_correct=final_sql is not None and episode.answer_matches(final_sql),
            format_ok=Episode.format_ok(transcript),
            transcript=transcript,
            seconds=round(time.monotonic() - started, 2),
        )


def vote(
    example: Example,
    attempts: Sequence[EpisodeRecord],
    db_root: Path,
    rule: Rule = FROZEN_BACKUP,
) -> VotedRecord:
    """Picks one of several attempts at a question by the rows their final SQL returns.

    Each attempt's final SQL is re-run on the question's database; the rule
    (dbscout.eval.pick.pick_by_rows) sees only those rows, never the correct SQL,
    its rows, or an attempt's reward or correctness.

    Args:
        example: The question; only its database is used.
        attempts: The attempts' records, in attempt order.
        db_root: Folder laid out the way SkyRL expects.
        rule: How to pick; FROZEN_BACKUP (docs/picking-frozen.md) by default.

    Returns:
        The picked attempt's record with every attempt attached; seconds is the
        attempts' total.
    """
    episode = Episode(example, db_root)
    rows = [
        None if record.final_sql is None else episode.result_rows(record.final_sql)
        for record in attempts
    ]
    picked = pick_by_rows(rows, rule)
    picked = 0 if picked is None else picked
    chosen = attempts[picked]
    return VotedRecord(
        **dataclasses.asdict(chosen)
        | {"seconds": round(sum(record.seconds for record in attempts), 2)},
        picked=picked,
        attempt_rows=tuple(None if result is None else len(result) for result in rows),
        attempts=tuple(record.to_dict() for record in attempts),
    )


class VotingRunner:
    """Answers each question several times and keeps the attempt the vote picks.

    Attempts run one after another with the same harness and prompt, so this is
    thread-safe if the inner runner is.
    """

    def __init__(
        self,
        runner: EpisodeRunner,
        db_root: Path,
        attempts: int,
        rule: Rule = FROZEN_BACKUP,
    ) -> None:
        """Creates a voting runner.

        Args:
            runner: Runs one attempt.
            db_root: Folder laid out the way SkyRL expects; the vote re-runs each
                attempt's final SQL there.
            attempts: Attempts per question.
            rule: How to pick; FROZEN_BACKUP by default.

        Raises:
            ValueError: If attempts is below 1.
        """
        if attempts < 1:
            raise ValueError(f"attempts must be at least 1, got {attempts}")
        self._runner, self._db_root = runner, db_root
        self._attempts, self._rule = attempts, rule

    def run(self, example: Example) -> VotedRecord:
        """Runs every attempt at one question and returns the vote's pick."""
        attempts = [self._runner.run(example) for _ in range(self._attempts)]
        return vote(example, attempts, self._db_root, self._rule)


def evaluate(
    examples: Iterable[Example],
    runner: QuestionRunner,
    run_dir: RunDir,
    on_record: Callable[[EpisodeRecord], None] | None = None,
    concurrency: int = 1,
) -> list[dict[str, Any]]:
    """Runs every example not yet recorded in run_dir, saving each record at once.

    Args:
        examples: Questions to run, in order.
        runner: Runs one question.
        run_dir: Where records are saved; questions already there are skipped.
        on_record: Called after each new record is saved, e.g. to show progress.
        concurrency: Questions in flight at once. Above 1, records are saved in
            the order questions finish, and the runner's model must be thread-safe.

    Returns:
        All records in run_dir, including ones from earlier, interrupted attempts.

    Raises:
        ValueError: If concurrency is below 1.
    """
    if concurrency < 1:
        raise ValueError(f"concurrency must be at least 1, got {concurrency}")
    done = {record["example_id"] for record in run_dir.load_records()}
    todo = [example for example in examples if example.id not in done]
    run_all = _run_in_order if concurrency == 1 else _run_in_threads
    for record in run_all(runner, todo, concurrency):
        run_dir.append(record.to_dict())
        if on_record is not None:
            on_record(record)
    return run_dir.load_records()


def _run_in_order(
    runner: QuestionRunner, examples: list[Example], _concurrency: int
) -> Iterator[EpisodeRecord]:
    # In the caller's thread: MLX models only run on the thread that loaded them.
    for example in examples:
        yield runner.run(example)


def _run_in_threads(
    runner: QuestionRunner, examples: list[Example], concurrency: int
) -> Iterator[EpisodeRecord]:
    # Threads suffice: episodes wait on the model server and on SQLite, which both
    # release the GIL. The first failure stops the run; queued questions are dropped
    # and questions in flight finish unrecorded, to be rerun on resume.
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        futures = [pool.submit(runner.run, example) for example in examples]
        for future in as_completed(futures):
            yield future.result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _restore_stop_tag(text: str) -> str:
    # OpenAI-style servers cut off the stop string; SkyRL's parser needs it.
    for tag in _STOP_TAGS:
        if text.count(f"<{tag}>") > text.count(f"</{tag}>"):
            return text + f"</{tag}>"
    return text


def _final_sql(action: str) -> str | None:
    match = _SOLUTION.search(action)
    return match.group(1).strip() if match else None
