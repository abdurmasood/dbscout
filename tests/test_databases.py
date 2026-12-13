import sqlite3
from pathlib import Path

import pytest

from dbscout.data.databases import build_bird_dev_root, make_databases_read_only
from tests.conftest import create_orders_db


def test_bird_dev_root_exposes_each_dev_database_where_skyrl_looks_for_bird(
    tmp_path: Path,
) -> None:
    dev_databases = tmp_path / "dev_databases"
    create_orders_db(dev_databases / "shop" / "shop.sqlite")
    create_orders_db(dev_databases / "school" / "school.sqlite")

    root = build_bird_dev_root(dev_databases, tmp_path / "bird_dev_root")

    for db_id in ("shop", "school"):
        linked = root / "bird" / "train" / "train_databases" / db_id / f"{db_id}.sqlite"
        assert linked.is_file()


def test_bird_dev_root_refuses_to_overwrite_an_existing_root(tmp_path: Path) -> None:
    dev_databases = tmp_path / "dev_databases"
    create_orders_db(dev_databases / "shop" / "shop.sqlite")
    output_root = tmp_path / "bird_dev_root"
    build_bird_dev_root(dev_databases, output_root)

    with pytest.raises(FileExistsError):
        build_bird_dev_root(dev_databases, output_root)


def test_read_only_databases_reject_committed_writes(tmp_path: Path) -> None:
    db_path = create_orders_db(tmp_path / "databases" / "shop" / "shop.sqlite")

    changed = make_databases_read_only(tmp_path / "databases")

    assert changed == 1
    connection = sqlite3.connect(db_path)
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        connection.execute("DELETE FROM orders")
        connection.commit()
    connection.close()


def test_read_only_follows_links_in_the_bird_dev_root(tmp_path: Path) -> None:
    dev_databases = tmp_path / "dev_databases"
    db_path = create_orders_db(dev_databases / "shop" / "shop.sqlite")
    root = build_bird_dev_root(dev_databases, tmp_path / "bird_dev_root")

    changed = make_databases_read_only(root)

    assert changed == 1
    assert not db_path.stat().st_mode & 0o222
