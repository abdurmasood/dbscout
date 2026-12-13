import zipfile
from pathlib import Path

import pytest

from dbscout.setup.bird_dev import prepare_bird_dev, unzip_bird_dev
from dbscout.setup.errors import (
    InsufficientSpaceError,
    MissingInputError,
    SetupError,
)
from dbscout.setup.paths import DataLayout
from dbscout.setup.pins import OMNISQL_DATABASES
from tests.conftest import create_orders_db

DEV = "data/bird/dev_20240627"


def make_archive(tmp_path: Path) -> Path:
    """A small data.zip with BIRD dev, dev_bird.json and data we must not unzip."""
    shop_db = create_orders_db(tmp_path / "source" / "shop.sqlite")
    archive_path = tmp_path / "data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr(f"{DEV}/dev.json", "[]")
        archive.write(shop_db, f"{DEV}/dev_databases/shop/shop.sqlite")
        archive.writestr("data/dev_bird.json", "[]")
        archive.writestr("data/dev_spider.json", "[]")
        archive.writestr("data/bird/train/train.json", "[]")
    return archive_path


def unzipped_files(folder: Path) -> list[str]:
    return sorted(
        str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()
    )


@pytest.fixture
def layout_with_zip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataLayout:
    """A data folder holding the small archive, accepted as the pinned data.zip."""
    layout = DataLayout(tmp_path / "sql")
    layout.db_files.mkdir(parents=True)
    make_archive(tmp_path).rename(layout.data_zip)
    monkeypatch.setattr(
        "dbscout.setup.bird_dev.missing_files",
        lambda repo, folder: [] if repo is OMNISQL_DATABASES else repo.files,
    )
    return layout


def test_unzips_only_bird_dev_and_dev_bird_json(tmp_path: Path) -> None:
    destination = tmp_path / "db_files"

    count = unzip_bird_dev(make_archive(tmp_path), destination)

    assert count == 3
    assert unzipped_files(destination) == [
        f"{DEV}/dev.json",
        f"{DEV}/dev_databases/shop/shop.sqlite",
        "data/dev_bird.json",
    ]


def test_rerun_leaves_complete_files_untouched(tmp_path: Path) -> None:
    archive, destination = make_archive(tmp_path), tmp_path / "db_files"
    unzip_bird_dev(archive, destination)
    marker = destination / "data" / "dev_bird.json"
    marker.write_text("XY")  # same size as "[]", so it counts as complete

    count = unzip_bird_dev(archive, destination)

    assert count == 0
    assert marker.read_text() == "XY"


def test_rerun_replaces_a_partly_written_file(tmp_path: Path) -> None:
    archive, destination = make_archive(tmp_path), tmp_path / "db_files"
    unzip_bird_dev(archive, destination)
    partial = destination / DEV / "dev_databases" / "shop" / "shop.sqlite"
    partial.write_bytes(b"truncated")

    count = unzip_bird_dev(archive, destination)

    assert count == 1
    assert partial.read_bytes().startswith(b"SQLite format 3")


def test_unzips_nothing_when_the_disk_is_too_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 0)
    destination = tmp_path / "db_files"

    with pytest.raises(InsufficientSpaceError):
        unzip_bird_dev(make_archive(tmp_path), destination)

    assert not destination.exists()


def test_prepare_builds_a_read_only_skyrl_root(layout_with_zip: DataLayout) -> None:
    prepare_bird_dev(layout_with_zip)

    linked = (
        layout_with_zip.bird_dev_root
        / "bird"
        / "train"
        / "train_databases"
        / "shop"
        / "shop.sqlite"
    )
    assert linked.is_file()
    assert not linked.stat().st_mode & 0o222


def test_prepare_is_safe_to_rerun(layout_with_zip: DataLayout) -> None:
    prepare_bird_dev(layout_with_zip)

    prepare_bird_dev(layout_with_zip)

    assert layout_with_zip.bird_dev_root.is_dir()


def test_prepare_rejects_a_root_missing_databases(layout_with_zip: DataLayout) -> None:
    layout_with_zip.bird_dev_root.mkdir()

    with pytest.raises(SetupError, match="missing databases"):
        prepare_bird_dev(layout_with_zip)


def test_prepare_requires_data_zip(tmp_path: Path) -> None:
    with pytest.raises(MissingInputError, match="just data"):
        prepare_bird_dev(DataLayout(tmp_path))
