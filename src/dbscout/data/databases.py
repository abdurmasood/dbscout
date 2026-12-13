"""Prepares database folders for SkyRL's text2sql environment."""

import os
import stat
from pathlib import Path

# SkyRL's environment only knows the BIRD *training* folder; it has no BIRD dev path.
_SKYRL_BIRD_SUBDIR = Path("bird") / "train" / "train_databases"


def build_bird_dev_root(dev_databases_dir: Path, output_root: Path) -> Path:
    """Builds a separate database root where SkyRL finds the BIRD dev databases.

    Each dev database is linked into the folder SkyRL reads for BIRD. Using a separate
    root keeps the dev databases apart from the real BIRD training databases.

    Args:
        dev_databases_dir: BIRD's dev_databases folder, one subfolder per db_id.
        output_root: New folder to create; pass it as the Episode's db_root.

    Returns:
        output_root.

    Raises:
        FileExistsError: If output_root already exists.
    """
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing root: {output_root}")

    links_dir = output_root / _SKYRL_BIRD_SUBDIR
    links_dir.mkdir(parents=True)
    for database_dir in sorted(dev_databases_dir.iterdir()):
        if database_dir.is_dir():
            (links_dir / database_dir.name).symlink_to(database_dir.resolve())
    return output_root


def make_databases_read_only(root: Path) -> int:
    """Removes write permission from every .sqlite file under root.

    A second layer under the read-only connections: SQLite opens a write-protected
    file read-only even if a connection asks for write access.

    Args:
        root: Folder to search recursively. Symlinked folders are followed, so the
            root from build_bird_dev_root works.

    Returns:
        How many files were changed.
    """
    write_bits = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH
    changed = 0
    for db_path in _find_sqlite_files(root):
        mode = db_path.stat().st_mode
        if mode & write_bits:
            db_path.chmod(mode & ~write_bits)
            changed += 1
    return changed


def _find_sqlite_files(root: Path) -> set[Path]:
    # Path.rglob does not follow symlinked folders before Python 3.13; os.walk can.
    # resolve() deduplicates a file reached through more than one link.
    return {
        (Path(folder) / name).resolve()
        for folder, _, names in os.walk(root, followlinks=True)
        for name in names
        if name.endswith(".sqlite")
    }
