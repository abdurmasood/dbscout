from pathlib import Path

import pytest

from dbscout.setup.disk import HEADROOM_BYTES, SpaceNeed, check_free_space
from dbscout.setup.errors import InsufficientSpaceError

GB = 1_000_000_000


def test_passes_when_free_space_covers_need_and_headroom(tmp_path: Path) -> None:
    check_free_space(
        [SpaceNeed(tmp_path, 5 * GB)], free_bytes=lambda _: 5 * GB + HEADROOM_BYTES
    )


def test_raises_with_need_and_free_space_when_short(tmp_path: Path) -> None:
    with pytest.raises(InsufficientSpaceError, match=r"needs 5\.0 GB.*2\.0 GB free"):
        check_free_space([SpaceNeed(tmp_path, 5 * GB)], free_bytes=lambda _: 2 * GB)


def test_adds_up_needs_on_the_same_disk(tmp_path: Path) -> None:
    needs = [SpaceNeed(tmp_path / "a", 3 * GB), SpaceNeed(tmp_path / "b", 3 * GB)]

    with pytest.raises(InsufficientSpaceError, match=r"needs 6\.0 GB"):
        check_free_space(needs, free_bytes=lambda _: 5 * GB)


def test_nothing_left_to_write_needs_no_space(tmp_path: Path) -> None:
    def no_disk_access(_: Path) -> int:
        raise AssertionError("should not measure free space")

    check_free_space([SpaceNeed(tmp_path, 0)], free_bytes=no_disk_access)


def test_measures_the_nearest_existing_folder_of_a_new_target(tmp_path: Path) -> None:
    measured = []

    def record(path: Path) -> int:
        measured.append(path)
        return 100 * GB

    check_free_space([SpaceNeed(tmp_path / "new" / "folder", GB)], free_bytes=record)

    assert measured == [tmp_path]
