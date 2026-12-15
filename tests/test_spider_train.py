from typing import Any

import pytest

from dbscout.data.errors import DatasetFormatError
from dbscout.data.prompt import build_skyrl_prompt
from dbscout.data.spider_train import (
    SchemaNames,
    build_spider_train_rows,
    find_leaks,
    schema_names,
)

SCHEMA = "CREATE TABLE singer (id number, name text);"
SQL = "SELECT count(*) FROM singer"


def spider_row(question: str = "How many singers are there?") -> dict[str, Any]:
    return {"db_id": "concert_singer", "question": question, "query": SQL}


def omnisql_row(question: str = "How many singers are there?") -> dict[str, str]:
    return {
        "input_seq": f"Task Overview:\nDatabase Schema:\n{SCHEMA}\n"
        "This schema describes the database's structure, including tables...\n\n"
        f"Question:\n{question}\n\nInstructions:\n- ...",
        "output_seq": "### Step-by-Step Solution: ...",
    }


def names(tables: list[str], columns: list[str]) -> SchemaNames:
    return SchemaNames(frozenset(tables), frozenset(columns))


# build_spider_train_rows


def test_builds_a_spider_row_with_the_training_columns_and_prompt() -> None:
    # Arrange
    spider_rows, omnisql_rows = [spider_row()], [omnisql_row()]

    # Act
    [row] = build_spider_train_rows(spider_rows, omnisql_rows)

    # Assert
    system, user = build_skyrl_prompt(SCHEMA, "", "How many singers are there?")
    assert row == {
        "input_seq": omnisql_rows[0]["input_seq"],
        "output_seq": "### Step-by-Step Solution: ...",
        "db_id": "concert_singer",
        "sql": SQL,
        "question": "How many singers are there?",
        "schema": SCHEMA,
        "data": "spider",
        "external_knowledge": "",
        "data_source": "spider",
        "prompt": [system, user],
        "env_class": "text2sql",
        "reward_spec": {"ground_truth": SQL, "method": "rule"},
        "extra_info": {"index": 0, "split": "train"},
    }


def test_index_is_the_position_in_spider_train() -> None:
    # Arrange
    questions = ["How many singers?", "List singer names."]

    # Act
    rows = build_spider_train_rows(
        [spider_row(q) for q in questions], [omnisql_row(q) for q in questions]
    )

    # Assert
    assert [row["extra_info"]["index"] for row in rows] == [0, 1]


def test_misaligned_files_are_an_error() -> None:
    # Arrange
    spider_rows, omnisql_rows = [spider_row("A?")], [omnisql_row("B?")]

    # Act / Assert
    with pytest.raises(DatasetFormatError, match="misaligned"):
        build_spider_train_rows(spider_rows, omnisql_rows)


def test_different_row_counts_are_an_error() -> None:
    # Arrange
    spider_rows, omnisql_rows = [spider_row()], []

    # Act / Assert
    with pytest.raises(DatasetFormatError, match="row counts differ"):
        build_spider_train_rows(spider_rows, omnisql_rows)


# schema_names


def test_schema_names_are_lowercase_without_punctuation_and_skip_the_star() -> None:
    # Arrange
    entry = {
        "table_names_original": ["Player_Attributes", "Team"],
        "column_names_original": [[-1, "*"], [0, "player_api_id"], [1, "Team Name"]],
    }

    # Act
    result = schema_names(entry)

    # Assert
    assert result == names(["playerattributes", "team"], ["playerapiid", "teamname"])


# find_leaks


def test_a_database_with_the_same_name_up_to_its_number_leaks() -> None:
    # Arrange
    candidates = {"world_1": names(["city"], ["name"])}
    references = {"world": names(["country"], ["code"])}

    # Act
    leaks = find_leaks(candidates, references)

    # Assert
    assert leaks["world_1"].reference == "world"
    assert leaks["world_1"].same_name


def test_a_database_sharing_most_table_names_leaks() -> None:
    # Arrange
    candidates = {"soccer_1": names(["team", "player", "league", "x"], ["a"])}
    references = {"european_football_2": names(["team", "player", "league"], ["b"])}

    # Act
    leaks = find_leaks(candidates, references)

    # Assert
    assert leaks["soccer_1"].table_share == pytest.approx(0.75)
    assert not leaks["soccer_1"].same_name


def test_a_database_sharing_many_column_names_leaks() -> None:
    # Arrange
    candidates = {"races": names(["a"], ["driverid", "raceid", "points"])}
    references = {"f1": names(["b"], ["driverid", "raceid", "points", "lap"])}

    # Act
    leaks = find_leaks(candidates, references)

    # Assert
    assert leaks["races"].column_share == pytest.approx(0.75)


def test_a_database_with_only_generic_names_in_common_does_not_leak() -> None:
    # Arrange
    candidates = {
        "music_1": names(["song", "artist", "genre"], ["name", "id", "rating"])
    }
    references = {
        "music_platform_2": names(
            ["podcasts", "reviews"],
            ["title", "id", "rating", "author", "itunesid", "slug", "content"],
        )
    }

    # Act
    leaks = find_leaks(candidates, references)

    # Assert
    assert leaks == {}


def test_a_leaking_database_maps_to_its_closest_reference() -> None:
    # Arrange
    candidates = {"x": names(["a", "b"], ["c"])}
    references = {
        "half": names(["a", "z"], ["q"]),
        "full": names(["a", "b"], ["q"]),
    }

    # Act
    leaks = find_leaks(candidates, references)

    # Assert
    assert leaks["x"].reference == "full"
