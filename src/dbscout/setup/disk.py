"""Checks there is room on disk before anything is downloaded or unzipped."""

import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from dbscout.setup.errors import InsufficientSpaceError

# Left free on top of what is needed, so a full download never fills the disk to zero.
HEADROOM_BYTES = 1_000_000_000


@dataclass(frozen=True)
class SpaceNeed:
    """Bytes that a step still has to write into one folder.

    Attributes:
        target: Folder the bytes go to; it need not exist yet.
        size: Bytes still to write.
    """

    target: Path
    size: int


def check_free_space(
    needs: Sequence[SpaceNeed],
    free_bytes: Callable[[Path], int] | None = None,
) -> None:
    """Raises unless every disk has room for the bytes headed to it.

    Needs on the same disk are added together, so the data folder and the Hugging
    Face cache are checked correctly whether or not they share a disk.

    Args:
        needs: What each step still has to write.
        free_bytes: Returns free bytes on the disk holding a path. Defaults to
            shutil.disk_usage.

    Raises:
        InsufficientSpaceError: If any disk is short, naming each one.
    """
    measure = free_bytes or _free_bytes
    totals: dict[int, tuple[Path, int]] = {}
    for need in needs:
        if need.size <= 0:
            continue
        existing = _nearest_existing(need.target)
        device = existing.stat().st_dev
        folder, total = totals.get(device, (existing, 0))
        totals[device] = (folder, total + need.size)

    shortfalls = []
    for folder, total in totals.values():
        free = measure(folder)
        if free < total + HEADROOM_BYTES:
            shortfalls.append(
                f"  {folder}: needs {format_gb(total)} "
                f"(+{format_gb(HEADROOM_BYTES)} headroom), {format_gb(free)} free"
            )
    if shortfalls:
        raise InsufficientSpaceError(
            "Not enough free disk space for what still has to be downloaded:\n"
            + "\n".join(shortfalls)
            + "\nFree some space, or point DBSCOUT_DATA (data) or HF_HOME (model) "
            "at a bigger disk."
        )


def format_gb(size: int) -> str:
    """Formats bytes as decimal gigabytes, the unit `df -H` and Finder use."""
    return f"{size / 1e9:.1f} GB"


def _free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _nearest_existing(path: Path) -> Path:
    # A target such as the data folder may not exist yet; its disk is its parent's.
    while not path.exists():
        path = path.parent
    return path
