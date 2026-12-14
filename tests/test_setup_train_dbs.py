import stat
import zipfile
from pathlib import Path

import pytest

from dbscout.setup.__main__ import main
from dbscout.setup.errors import InsufficientSpaceError, MissingInputError
from dbscout.setup.paths import DataLayout
from dbscout.setup.pins import OMNISQL_DATABASES
from dbscout.setup.train_dbs import (
    BIRD_TRAIN_DATABASE_PREFIXES,
    prepare_training_databases,
)
from tests.conftest import create_orders_db

SYNSQL_DB = "data/SynSQL-2.5M/databases/shop/shop.sqlite"
SPIDER_DB = "data/spider/database/concert/concert.sqlite"
SPIDER_SCHEMA = "data/spider/database/concert/schema.sql"
BIRD_TRAIN_DB = "data/bird/train/train_databases/y/y.sqlite"


def make_archive(tmp_path: Path) -> Path:
    """A small data.zip with training databases and files we must not unzip."""
    shop_db = create_orders_db(tmp_path / "source" / "shop.sqlite")
    archive_path = tmp_path / "data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(shop_db, SYNSQL_DB)
        archive.write(shop_db, SPIDER_DB)
        archive.writestr(SPIDER_SCHEMA, "CREATE TABLE concert (id INTEGER);")
        archive.writestr("data/SynSQL-2.5M/data.json", "[]")
        archive.writestr("data/spider/test_database/x/x.sqlite", "")
        archive.write(shop_db, BIRD_TRAIN_DB)
        archive.writestr("data/bird/train/train.json", "[]")
        archive.writestr("data/bird/dev_20240627/dev_databases/z/z.sqlite", "")
    return archive_path


def unzipped_files(folder: Path) -> list[str]:
    return sorted(
        str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()
    )


@pytest.fixture
def layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataLayout:
    """A data folder holding the small archive, accepted as the pinned data.zip."""
    layout = DataLayout(tmp_path / "sql")
    layout.db_files.mkdir(parents=True)
    make_archive(tmp_path).rename(layout.data_zip)
    monkeypatch.setattr(
        "dbscout.setup.train_dbs.missing_files",
        lambda repo, folder: [] if repo is OMNISQL_DATABASES else repo.files,
    )
    return layout


def test_unzips_only_the_synsql_and_spider_database_folders(
    layout: DataLayout,
) -> None:
    count = prepare_training_databases(layout)

    assert count == 3
    assert unzipped_files(layout.unzipped) == sorted(
        [
            "SynSQL-2.5M/databases/shop/shop.sqlite",
            "spider/database/concert/concert.sqlite",
            "spider/database/concert/schema.sql",
        ]
    )


def test_bird_train_unzips_only_the_bird_train_database_folder(
    layout: DataLayout,
) -> None:
    count = prepare_training_databases(layout, BIRD_TRAIN_DATABASE_PREFIXES)

    assert count == 1
    assert unzipped_files(layout.unzipped) == ["bird/train/train_databases/y/y.sqlite"]
    mode = (layout.db_files / BIRD_TRAIN_DB).stat().st_mode
    assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_makes_the_unzipped_databases_read_only(layout: DataLayout) -> None:
    prepare_training_databases(layout)

    for member in (SYNSQL_DB, SPIDER_DB):
        mode = (layout.db_files / member).stat().st_mode
        assert not mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_rerun_skips_complete_files(layout: DataLayout) -> None:
    prepare_training_databases(layout)

    assert prepare_training_databases(layout) == 0


def test_rerun_replaces_a_partial_file(layout: DataLayout) -> None:
    prepare_training_databases(layout)
    partial = layout.db_files / SYNSQL_DB
    partial.chmod(0o644)
    partial.write_bytes(b"cut short")

    assert prepare_training_databases(layout) == 1
    assert partial.stat().st_size > len(b"cut short")


def test_refuses_to_start_without_data_zip(tmp_path: Path) -> None:
    with pytest.raises(MissingInputError, match="run `just data` first"):
        prepare_training_databases(DataLayout(tmp_path / "sql"))


def test_checks_disk_space_before_unzipping(
    layout: DataLayout, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 0)

    with pytest.raises(InsufficientSpaceError):
        prepare_training_databases(layout)
    assert not layout.unzipped.exists()


def test_cli_step_reports_a_missing_data_zip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DBSCOUT_DATA", str(tmp_path / "sql"))

    assert main(["train-dbs"]) == 1
    assert "run `just data` first" in capsys.readouterr().err


def test_bird_train_cli_step_reports_a_missing_data_zip(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("DBSCOUT_DATA", str(tmp_path / "sql"))

    assert main(["bird-train-dbs"]) == 1
    assert "run `just data` first" in capsys.readouterr().err
