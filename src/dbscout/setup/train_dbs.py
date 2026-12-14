"""Unzips the databases SkyRL's SQL training recipe reads from OmniSQL's data.zip.

SkyRL-SQL-653 trains on SynSQL-2.5M and Spider questions and validates on Spider
dev, so the recipe needs only those two database folders (1.8 GB unzipped), not the
whole 22.2 GB archive. Training on BIRD train also needs its 69 databases (32.4 GB
unzipped), byte-identical in data.zip to BIRD's own train.zip.
"""

import zipfile
from collections.abc import Sequence
from pathlib import Path

from dbscout.data.databases import make_databases_read_only
from dbscout.setup.disk import SpaceNeed, check_free_space, format_gb
from dbscout.setup.downloads import missing_files
from dbscout.setup.errors import MissingInputError
from dbscout.setup.paths import DataLayout
from dbscout.setup.pins import OMNISQL_DATABASES

# The folders SkyRL's text2sql env reads for data="synsql" and data="spider"
# (skyrl_gym/envs/sql/env.py), relative to the archive root.
TRAINING_DATABASE_PREFIXES = ("data/SynSQL-2.5M/databases/", "data/spider/database/")
# The folder SkyRL's text2sql env reads for data="bird".
BIRD_TRAIN_DATABASE_PREFIXES = ("data/bird/train/train_databases/",)


def training_database_members(
    archive: zipfile.ZipFile, prefixes: Sequence[str] = TRAINING_DATABASE_PREFIXES
) -> list[zipfile.ZipInfo]:
    """Lists the archive's files under the given database folders."""
    return [
        info
        for info in archive.infolist()
        if not info.is_dir() and info.filename.startswith(tuple(prefixes))
    ]


def prepare_training_databases(
    layout: DataLayout, prefixes: Sequence[str] = TRAINING_DATABASE_PREFIXES
) -> int:
    """Unzips training databases into the data folder and makes them read-only.

    Files already present at the right size are skipped, so this is safe to rerun.
    After it, pass layout.unzipped to SkyRL as environment.skyrl_gym.text2sql.db_path.

    Args:
        layout: Where data.zip is and where to unzip.
        prefixes: The archive folders to unzip: the SynSQL and Spider databases by
            default, or BIRD_TRAIN_DATABASE_PREFIXES.

    Returns:
        How many files were unzipped.

    Raises:
        MissingInputError: If data.zip has not been downloaded.
        InsufficientSpaceError: Before unzipping anything, if the disk is short.
    """
    if missing_files(OMNISQL_DATABASES, layout.db_files):
        raise MissingInputError(
            f"{layout.data_zip} is missing or incomplete; run `just data` first"
        )
    count = _unzip_missing(layout.data_zip, layout.db_files, prefixes)
    changed = sum(
        make_databases_read_only(layout.db_files / prefix) for prefix in prefixes
    )
    print(f"Made {changed} training database file(s) read-only", flush=True)
    return count


def _unzip_missing(data_zip: Path, destination: Path, prefixes: Sequence[str]) -> int:
    with zipfile.ZipFile(data_zip) as archive:
        pending = [
            info
            for info in training_database_members(archive, prefixes)
            if not _is_complete(destination / info.filename, info.file_size)
        ]
        if not pending:
            print(f"Training databases: complete in {destination}, skipping")
            return 0
        size = sum(info.file_size for info in pending)
        check_free_space([SpaceNeed(destination, size)])
        print(
            f"Training databases: unzipping {len(pending)} file(s), {format_gb(size)}",
            flush=True,
        )
        for info in pending:
            target = destination / info.filename
            if target.exists():
                # A partial file from an interrupted run; read-only after a full one.
                target.chmod(0o644)
            archive.extract(info, destination)
    return len(pending)


def _is_complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size
