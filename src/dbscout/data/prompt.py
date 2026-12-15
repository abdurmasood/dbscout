"""SkyRL's text2sql prompt format.

Verified against SkyRL-SQL-653: all 1,687 rows share one system message, and every
user message rebuilds exactly from (schema, external knowledge, question).
"""

import hashlib
from enum import StrEnum
from importlib.resources import files

from dbscout.data.errors import DatasetFormatError
from dbscout.data.example import Message

# Copied byte-for-byte from SkyRL-SQL-653. Its {db_details}-style placeholders are
# deliberately left unfilled: that is the format the model is trained on.
_SYSTEM_PROMPT = (
    files("dbscout.data")
    .joinpath("skyrl_system_prompt.txt")
    .read_text(encoding="utf-8")
)

_FINAL_ANSWER_LINE = (
    "- If you find no further exploration is needed or reaches max turns, you MUST "
    "directly provide the final SQL query solution inside <solution>...</solution>. \n"
)
_CHECK_FINAL_SQL_LINE = (
    "- Before you give the final <solution>, run your final SQL once in a <sql> block "
    "and check that its result makes sense.\n"
)


class PromptVariant(StrEnum):
    """Which system prompt an eval sends. Only SKYRL is what training uses."""

    SKYRL = "skyrl"  # SkyRL-SQL-653's prompt, byte for byte
    # One added line, right after the final-answer line: run the final SQL first.
    CHECK_FINAL_SQL = "check-final-sql"


def system_prompt(variant: PromptVariant = PromptVariant.SKYRL) -> str:
    """Returns the system prompt text of a variant."""
    if variant is PromptVariant.SKYRL:
        return _SYSTEM_PROMPT
    if _SYSTEM_PROMPT.count(_FINAL_ANSWER_LINE) != 1:
        raise DatasetFormatError("system prompt has no single final-answer line")
    return _SYSTEM_PROMPT.replace(
        _FINAL_ANSWER_LINE, _FINAL_ANSWER_LINE + _CHECK_FINAL_SQL_LINE
    )


def system_prompt_sha256(variant: PromptVariant = PromptVariant.SKYRL) -> str:
    """SHA-256 of a variant's system prompt as UTF-8, as run manifests record it."""
    return hashlib.sha256(system_prompt(variant).encode("utf-8")).hexdigest()


# OmniSQL's prompts wrap the schema in these lines. SkyRL's schema text is exactly
# what sits between them (verified on all 1,034 Spider dev rows).
_SCHEMA_START = "Database Schema:\n"
_SCHEMA_END = "\nThis schema describes the database's structure"


def build_skyrl_prompt(
    schema: str,
    external_knowledge: str,
    question: str,
    variant: PromptVariant = PromptVariant.SKYRL,
) -> tuple[Message, Message]:
    """Builds the system and user messages SkyRL's text2sql training uses.

    Args:
        schema: CREATE TABLE statements with example values, OmniSQL style.
        external_knowledge: Hints for the question; empty string if none.
        question: The natural-language question.
        variant: The system prompt; the default is the one training uses.

    Returns:
        The system message and the user message.
    """
    user_content = (
        f"{{db_details}}:{schema};\n"
        f" {{external_knowledge}}: {external_knowledge};\n"
        f" {{question}}: {question}"
    )
    return (
        {"role": "system", "content": system_prompt(variant)},
        {"role": "user", "content": user_content},
    )


def extract_omnisql_schema(input_seq: str) -> str:
    """Returns the schema text from an OmniSQL-formatted prompt.

    Raises:
        DatasetFormatError: If the schema markers are missing.
    """
    start = input_seq.find(_SCHEMA_START)
    end = input_seq.find(_SCHEMA_END, start)
    if start == -1 or end == -1:
        raise DatasetFormatError("OmniSQL prompt has no schema markers")
    return input_seq[start + len(_SCHEMA_START) : end]
