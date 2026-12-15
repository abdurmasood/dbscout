"""Loads BIRD dev questions as Examples in SkyRL's prompt format."""

import json
from itertools import islice
from pathlib import Path
from typing import Any

from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import DataSource, Example
from dbscout.data.prompt import (
    PromptVariant,
    build_skyrl_prompt,
    extract_omnisql_schema,
)


def load_bird_dev(
    bird_json: Path,
    omnisql_json: Path,
    limit: int | None = None,
    prompt_variant: PromptVariant = PromptVariant.SKYRL,
) -> list[Example]:
    """Loads BIRD dev questions, taking each database's schema text from OmniSQL.

    BIRD's dev.json has the questions, hints and correct SQL. OmniSQL's dev_bird.json
    has the same questions in the same order, with the schema already written in the
    format SkyRL's prompts use.

    Args:
        bird_json: BIRD's dev.json.
        omnisql_json: OmniSQL's dev_bird.json.
        limit: Load only the first N questions.
        prompt_variant: The system prompt; the default is the one training uses.

    Returns:
        One Example per question, in file order.

    Raises:
        DatasetFormatError: If the files don't line up or a row is malformed.
    """
    bird_rows = json.loads(bird_json.read_text(encoding="utf-8"))
    omnisql_rows = json.loads(omnisql_json.read_text(encoding="utf-8"))
    if len(bird_rows) != len(omnisql_rows):
        raise DatasetFormatError(
            f"row counts differ: {len(bird_rows)} in {bird_json.name}, "
            f"{len(omnisql_rows)} in {omnisql_json.name}"
        )

    pairs = islice(zip(bird_rows, omnisql_rows), limit)
    return [
        _to_example(bird_row, omnisql_row, prompt_variant)
        for bird_row, omnisql_row in pairs
    ]


def _to_example(
    bird_row: dict[str, Any], omnisql_row: dict[str, Any], variant: PromptVariant
) -> Example:
    try:
        question_id = bird_row["question_id"]
        gold_sql = bird_row["SQL"]
        # The files share no ID column; the correct SQL is identical in every row
        # (1,534 of 1,534), so it confirms the pairing.
        if omnisql_row["output_seq"].strip() != gold_sql.strip():
            raise DatasetFormatError(f"rows misaligned at question_id {question_id}")
        evidence = bird_row["evidence"]
        return Example(
            id=f"bird-dev-{question_id}",
            db_id=bird_row["db_id"],
            data_source=DataSource.BIRD,
            question=bird_row["question"],
            gold_sql=gold_sql,
            prompt=build_skyrl_prompt(
                extract_omnisql_schema(omnisql_row["input_seq"]),
                evidence,
                bird_row["question"],
                variant,
            ),
            evidence=evidence or None,
            difficulty=bird_row["difficulty"],
        )
    except KeyError as missing:
        raise DatasetFormatError(f"row is missing field {missing}") from missing
