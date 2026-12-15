"""Converts BIRD train into SkyRL's training parquet rows, and decides which to drop.

BIRD's train.json has the questions, hints and correct SQL. OmniSQL's train_bird.json
has the same questions in the same order with the schema already written in the
format SkyRL's prompts use, as dev_bird.json does for BIRD dev (see bird.py). The
rows built here have train.parquet's columns, and their prompt is built the way
dbscout eval builds BIRD dev's, hint included, so training and scoring prompts match.

Pure: no SQL, no parquet. scripts/train/build_bird_train.py runs the correct SQL and
writes the files.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource
from dbscout.data.prompt import build_skyrl_prompt, extract_omnisql_schema
from dbscout.data.train_filter import DropReason, drop_reason, is_date_dependent

# OmniSQL writes the question as "<evidence>\n<question>" between these markers.
_QUESTION_START = "\nQuestion:\n"
_QUESTION_END = "\n\nInstructions:"

# train.parquet's values for every row (SkyRL-SQL-653).
_ENV_CLASS = "text2sql"
_REWARD_METHOD = "rule"
_SPLIT = "train"


def build_bird_train_rows(
    bird_rows: Sequence[dict[str, Any]], omnisql_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Builds one train.parquet row per BIRD train question, in file order.

    Args:
        bird_rows: BIRD's train.json.
        omnisql_rows: OmniSQL's train_bird.json.

    Returns:
        Rows with train.parquet's columns. extra_info.index is the question's
        position in train.json, so it still names the question after filtering.

    Raises:
        DatasetFormatError: If the files don't line up or a row is malformed.
    """
    if len(bird_rows) != len(omnisql_rows):
        raise DatasetFormatError(
            f"row counts differ: {len(bird_rows)} BIRD rows, "
            f"{len(omnisql_rows)} OmniSQL rows"
        )
    return [
        _to_row(index, bird_row, omnisql_row)
        for index, (bird_row, omnisql_row) in enumerate(zip(bird_rows, omnisql_rows))
    ]


def _to_row(
    index: int, bird_row: dict[str, Any], omnisql_row: dict[str, Any]
) -> dict[str, Any]:
    try:
        question, evidence, gold_sql = (
            bird_row["question"],
            bird_row["evidence"],
            bird_row["SQL"],
        )
        input_seq = omnisql_row["input_seq"]
        # The files share no ID column, and OmniSQL's output_seq is a worked answer,
        # not the correct SQL; the question text confirms the pairing instead.
        if omnisql_question(input_seq) != _joined_question(evidence, question):
            raise DatasetFormatError(f"rows misaligned at train.json index {index}")
        schema = extract_omnisql_schema(input_seq)
        system, user = build_skyrl_prompt(schema, evidence, question)
        return {
            "input_seq": input_seq,
            "output_seq": omnisql_row["output_seq"],
            "db_id": bird_row["db_id"],
            "sql": gold_sql,
            "question": question,
            "schema": schema,
            "data": DataSource.BIRD.value,
            "external_knowledge": evidence,
            "data_source": DataSource.BIRD.value,
            "prompt": [system, user],
            "env_class": _ENV_CLASS,
            "reward_spec": {"ground_truth": gold_sql, "method": _REWARD_METHOD},
            "extra_info": {"index": index, "split": _SPLIT},
        }
    except KeyError as missing:
        raise DatasetFormatError(f"row {index} is missing field {missing}") from missing


def omnisql_question(input_seq: str) -> str:
    """The question text of an OmniSQL prompt (with BIRD's evidence line, if any).

    Raises:
        DatasetFormatError: If the question markers are missing.
    """
    start = input_seq.find(_QUESTION_START)
    end = input_seq.find(_QUESTION_END, start)
    if start == -1 or end == -1:
        raise DatasetFormatError("OmniSQL prompt has no question markers")
    return input_seq[start + len(_QUESTION_START) : end]


def _joined_question(evidence: str, question: str) -> str:
    return f"{evidence}\n{question}" if evidence else question


@dataclass(frozen=True)
class GoldRun:
    """The correct SQL's result as SkyRL's grader computes it.

    Attributes:
        rows: The result set, or None if the SQL failed or was interrupted.
        timed_out: Whether it was still running at the grader's timeout.
    """

    rows: frozenset | None
    timed_out: bool = False


def bird_drop_reason(gold_sql: str, run: GoldRun) -> DropReason | None:
    """Decides whether one BIRD train question stays.

    Applies train_filter's rules, the ones used for SkyRL's set, and also drops
    questions whose correct SQL fails or times out: SkyRL would score every answer
    to them 0.

    Args:
        gold_sql: The question's correct SQL.
        run: Its result.

    Returns:
        Why to drop the question, or None to keep it.
    """
    if is_date_dependent(gold_sql):
        return DropReason.DATE_DEPENDENT
    if run.timed_out:
        return DropReason.GOLD_TIMEOUT
    if run.rows is None:
        return DropReason.GOLD_ERROR
    return drop_reason(gold_sql, run.rows)


@dataclass(frozen=True)
class DevOverlap:
    """Where BIRD train touches BIRD dev.

    Attributes:
        db_ids: Databases in both.
        questions: Question texts in both, compared after normalize_question.
    """

    db_ids: frozenset[str]
    questions: frozenset[str]

    def __bool__(self) -> bool:
        return bool(self.db_ids or self.questions)


def normalize_question(question: str) -> str:
    """Lowercases and collapses whitespace, so trivial edits still match."""
    return " ".join(question.lower().split())


def find_dev_overlap(
    train_rows: Iterable[dict[str, Any]], dev_rows: Iterable[dict[str, Any]]
) -> DevOverlap:
    """Finds BIRD dev databases or questions that also appear in the training rows.

    Args:
        train_rows: Rows with db_id and question.
        dev_rows: BIRD's dev.json rows.

    Returns:
        The overlap; falsy when there is none.
    """
    train_rows, dev_rows = list(train_rows), list(dev_rows)
    db_ids = {row["db_id"] for row in train_rows} & {row["db_id"] for row in dev_rows}
    questions = {normalize_question(row["question"]) for row in train_rows} & {
        normalize_question(row["question"]) for row in dev_rows
    }
    return DevOverlap(frozenset(db_ids), frozenset(questions))
