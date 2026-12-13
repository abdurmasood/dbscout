"""Unzips BIRD dev from OmniSQL's data.zip and prepares it for SkyRL."""

import zipfile
from pathlib import Path

from dbscout.data.databases import build_bird_dev_root, make_databases_read_only
from dbscout.setup.disk import SpaceNeed, check_free_space, format_gb
from dbscout.setup.downloads import missing_files
from dbscout.setup.errors import MissingInputError, SetupError
from dbscout.setup.paths import DataLayout
from dbscout.setup.pins import OMNISQL_DATABASES

BIRD_DEV_MEMBER_PREFIX = "data/bird/dev_20240627/"
OMNISQL_DEV_MEMBER = "data/dev_bird.json"

# Unzipped size of the members above in the pinned data.zip. Used for the disk
# check before data.zip has been downloaded and can be read.
BIRD_DEV_UNZIPPED_SIZE = 1_719_983_024


def bird_dev_members(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    """Lists the archive's files that make up BIRD dev: the folder plus dev_bird.json."""
    return [
        info
        for info in archive.infolist()
        if not info.is_dir()
        and (
            info.filename.startswith(BIRD_DEV_MEMBER_PREFIX)
            or info.filename == OMNISQL_DEV_MEMBER
        )
    ]


def members_to_unzip(
    archive: zipfile.ZipFile, destination: Path
) -> list[zipfile.ZipInfo]:
    """Lists BIRD dev files absent from destination or the wrong size."""
    return [
        info
        for info in bird_dev_members(archive)
        if not _is_complete(destination / info.filename, info.file_size)
    ]


def bird_dev_space_need(layout: DataLayout) -> SpaceNeed:
    """Bytes the BIRD dev step still has to unzip."""
    if not missing_files(OMNISQL_DATABASES, layout.db_files):
        with zipfile.ZipFile(layout.data_zip) as archive:
            pending = members_to_unzip(archive, layout.db_files)
        return SpaceNeed(layout.db_files, sum(info.file_size for info in pending))
    if layout.bird_dev_json.is_file() and layout.omnisql_dev_json.is_file():
        return SpaceNeed(layout.db_files, 0)
    return SpaceNeed(layout.db_files, BIRD_DEV_UNZIPPED_SIZE)


def prepare_bird_dev(layout: DataLayout) -> None:
    """Unzips BIRD dev, builds SkyRL's database root and makes the databases read-only.

    Each part is skipped when already done, so this is safe to rerun.

    Raises:
        MissingInputError: If data.zip has not been downloaded.
        InsufficientSpaceError: Before unzipping anything, if the disk is short.
        SetupError: If an existing database root is missing databases.
    """
    if missing_files(OMNISQL_DATABASES, layout.db_files):
        raise MissingInputError(
            f"{layout.data_zip} is missing or incomplete; run `just data` first"
        )
    unzip_bird_dev(layout.data_zip, layout.db_files)
    _ensure_bird_dev_root(layout)
    changed = make_databases_read_only(layout.bird_dev_root)
    print(f"Made {changed} database file(s) read-only", flush=True)


def unzip_bird_dev(data_zip: Path, destination: Path) -> int:
    """Unzips the BIRD dev files not already present in destination.

    Args:
        data_zip: OmniSQL's data.zip.
        destination: Folder that receives the archive's data/ folder.

    Returns:
        How many files were unzipped.

    Raises:
        InsufficientSpaceError: Before unzipping anything, if the disk is short.
    """
    with zipfile.ZipFile(data_zip) as archive:
        pending = members_to_unzip(archive, destination)
        if not pending:
            print(f"BIRD dev: complete in {destination / 'data'}, skipping", flush=True)
            return 0
        size = sum(info.file_size for info in pending)
        check_free_space([SpaceNeed(destination, size)])
        print(f"BIRD dev: unzipping {len(pending)} file(s), {format_gb(size)}")
        for info in pending:
            archive.extract(info, destination)
    return len(pending)


def _ensure_bird_dev_root(layout: DataLayout) -> None:
    root = layout.bird_dev_root
    if not root.exists():
        build_bird_dev_root(layout.bird_dev_databases, root)
        print(f"Built SkyRL database root at {root}", flush=True)
        return

    # build_bird_dev_root links every dev database; any gap means a past run broke.
    links_dir = root / "bird" / "train" / "train_databases"
    expected = {d.name for d in layout.bird_dev_databases.iterdir() if d.is_dir()}
    present = {d.name for d in links_dir.iterdir()} if links_dir.is_dir() else set()
    if expected - present:
        raise SetupError(
            f"{root} is missing databases {sorted(expected - present)}; "
            "remove that folder and rerun `just bird-dev`"
        )
    print(f"SkyRL database root: complete at {root}, skipping", flush=True)


def _is_complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size
