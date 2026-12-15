import pytest

from dbscout.data.errors import DatasetFormatError
from dbscout.data.train_merge import merge_training_rows, question_key


def row(data: str, index: int, db_id: str = "shop") -> dict:
    return {"data": data, "db_id": db_id, "extra_info": {"index": index}}


def test_keeps_every_row_part_after_part() -> None:
    bird = [row("bird", 0), row("bird", 1)]
    spider = [row("spider", 5)]

    merged = merge_training_rows([bird, spider], forbidden_databases=[])

    assert merged == bird + spider


def test_same_index_in_different_data_sets_is_two_questions() -> None:
    merged = merge_training_rows(
        [[row("bird", 7)], [row("spider", 7)]], forbidden_databases=[]
    )

    assert [question_key(r) for r in merged] == [("bird", 7), ("spider", 7)]


def test_rejects_a_question_listed_twice() -> None:
    with pytest.raises(DatasetFormatError, match="twice"):
        merge_training_rows([[row("spider", 3)], [row("spider", 3)]], [])


def test_rejects_a_forbidden_database_from_any_data_set() -> None:
    parts = [[row("bird", 0, "airline")], [row("spider", 0, "formula_1")]]

    with pytest.raises(DatasetFormatError, match="airline.*formula_1"):
        merge_training_rows(parts, forbidden_databases={"formula_1", "airline"})


def test_rejects_parts_with_different_columns() -> None:
    extra = row("spider", 1) | {"question": "q"}

    with pytest.raises(DatasetFormatError, match="columns differ"):
        merge_training_rows([[row("bird", 0)], [extra]], [])
