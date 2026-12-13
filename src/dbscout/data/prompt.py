"""SkyRL's text2sql prompt format.

Verified against SkyRL-SQL-653: all 1,687 rows share one system message, and every
user message rebuilds exactly from (schema, external knowledge, question).
"""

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

# OmniSQL's prompts wrap the schema in these lines. SkyRL's schema text is exactly
# what sits between them (verified on all 1,034 Spider dev rows).
_SCHEMA_START = "Database Schema:\n"
_SCHEMA_END = "\nThis schema describes the database's structure"


def build_skyrl_prompt(
    schema: str, external_knowledge: str, question: str
) -> tuple[Message, Message]:
    """Builds the system and user messages SkyRL's text2sql training uses.

    Args:
        schema: CREATE TABLE statements with example values, OmniSQL style.
        external_knowledge: Hints for the question; empty string if none.
        question: The natural-language question.

    Returns:
        The system message and the user message.
    """
    user_content = (
        f"{{db_details}}:{schema};\n"
        f" {{external_knowledge}}: {external_knowledge};\n"
        f" {{question}}: {question}"
    )
    return (
        {"role": "system", "content": _SYSTEM_PROMPT},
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
