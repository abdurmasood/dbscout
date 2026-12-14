import sqlite3
from pathlib import Path

import pytest

TINY_DB_ID = "tiny"


def create_orders_db(db_path: Path) -> Path:
    """Creates a small SQLite database with one table of five orders."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, status TEXT, total REAL)"
        )
        connection.executemany(
            "INSERT INTO orders (id, status, total) VALUES (?, ?, ?)",
            [
                (1, "SHIPPED", 10.0),
                (2, "CANCELED", 20.0),
                (3, "SHIPPED", 30.0),
                (4, "PENDING", None),
                (5, "SHIPPED", 50.0),
            ],
        )
    connection.close()
    return db_path


@pytest.fixture
def tiny_db(tmp_path: Path) -> Path:
    """A small SQLite database with one table of five orders."""
    return create_orders_db(tmp_path / "tiny.sqlite")


@pytest.fixture
def spider_db_root(tmp_path: Path) -> Path:
    """A database root in SkyRL's layout, holding the tiny database as Spider data."""
    db_root = tmp_path / "db_root"
    create_orders_db(
        db_root / "spider" / "database" / TINY_DB_ID / f"{TINY_DB_ID}.sqlite"
    )
    return db_root


class ChatMLTokenizer:
    """Renders chat messages the way Qwen's template does, without loading a model."""

    eos_token = "<|im_end|>"

    def apply_chat_template(
        self,
        conversation: list,
        *,
        tokenize: bool,
        add_generation_prompt: bool,
    ) -> str:
        assert tokenize is False
        text = "".join(
            f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation
        )
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")
