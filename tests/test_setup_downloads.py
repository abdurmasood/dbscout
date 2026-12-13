import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from dbscout.setup.downloads import (
    HubDownloader,
    download_data,
    download_model,
    missing_files,
)
from dbscout.setup.errors import IncompleteDownloadError, InsufficientSpaceError
from dbscout.setup.paths import DataLayout, snapshot_dir
from dbscout.setup.pins import (
    OMNISQL_DATABASES,
    QWEN3_4B,
    SKYRL_QUESTIONS,
    PinnedRepo,
)


def write_sparse(path: Path, size: int) -> None:
    """Creates a file of the given size without using that much disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.truncate(size)


def fill(repo: PinnedRepo, folder: Path) -> None:
    for pinned in repo.files:
        write_sparse(folder / pinned.name, pinned.size)


class FakeDownloader:
    """Records requests and writes files of the pinned size, like a real download."""

    def __init__(self, writes_files: bool = True) -> None:
        self.calls: list[tuple[str, str, list[str]]] = []
        self._writes_files = writes_files

    def download_files(
        self, repo: PinnedRepo, filenames: Sequence[str], local_dir: Path
    ) -> None:
        self.calls.append((repo.repo_id, repo.revision, list(filenames)))
        self._write(repo, filenames, local_dir)

    def download_snapshot(
        self, repo: PinnedRepo, filenames: Sequence[str], hub_cache: Path
    ) -> None:
        self.calls.append((repo.repo_id, repo.revision, list(filenames)))
        self._write(repo, filenames, snapshot_dir(hub_cache, repo))

    def _write(self, repo: PinnedRepo, filenames: Sequence[str], folder: Path) -> None:
        if self._writes_files:
            for pinned in repo.files:
                if pinned.name in filenames:
                    write_sparse(folder / pinned.name, pinned.size)


@pytest.fixture(autouse=True)
def plenty_of_space(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 10**15)


def test_skips_data_already_present_and_complete(tmp_path: Path) -> None:
    layout = DataLayout(tmp_path)
    fill(SKYRL_QUESTIONS, layout.root)
    fill(OMNISQL_DATABASES, layout.db_files)
    downloader = FakeDownloader()

    download_data(layout, downloader)

    assert downloader.calls == []


def test_downloads_only_missing_files_at_the_pinned_revision(tmp_path: Path) -> None:
    layout = DataLayout(tmp_path)
    write_sparse(layout.root / "train.parquet", 4_212_422)
    downloader = FakeDownloader()

    download_data(layout, downloader)

    assert downloader.calls == [
        (SKYRL_QUESTIONS.repo_id, SKYRL_QUESTIONS.revision, ["validation.parquet"]),
        (OMNISQL_DATABASES.repo_id, OMNISQL_DATABASES.revision, ["data.zip"]),
    ]


def test_file_of_the_wrong_size_counts_as_missing(tmp_path: Path) -> None:
    write_sparse(tmp_path / "train.parquet", 10)
    write_sparse(tmp_path / "validation.parquet", 616_278)

    missing = missing_files(SKYRL_QUESTIONS, tmp_path)

    assert [pinned.name for pinned in missing] == ["train.parquet"]


def test_raises_when_a_download_leaves_files_missing(tmp_path: Path) -> None:
    with pytest.raises(IncompleteDownloadError, match="train.parquet"):
        download_data(DataLayout(tmp_path), FakeDownloader(writes_files=False))


def test_downloads_nothing_when_the_disk_is_too_small(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 1_000_000)
    downloader = FakeDownloader()

    with pytest.raises(InsufficientSpaceError):
        download_data(DataLayout(tmp_path), downloader)
    with pytest.raises(InsufficientSpaceError):
        download_model(tmp_path / "hub", downloader)

    assert downloader.calls == []


def test_disk_check_counts_only_what_is_still_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Enough for the parquet files, far too little for data.zip.
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 2 * 10**9)
    layout = DataLayout(tmp_path)
    fill(OMNISQL_DATABASES, layout.db_files)
    downloader = FakeDownloader()

    download_data(layout, downloader)

    assert [call[2] for call in downloader.calls] == [
        ["train.parquet", "validation.parquet"]
    ]


def test_skips_model_already_in_the_cache(tmp_path: Path) -> None:
    fill(QWEN3_4B, snapshot_dir(tmp_path, QWEN3_4B))
    downloader = FakeDownloader()

    download_model(tmp_path, downloader)

    assert downloader.calls == []


def test_downloads_missing_model_files_into_the_pinned_snapshot(
    tmp_path: Path,
) -> None:
    folder = snapshot_dir(tmp_path, QWEN3_4B)
    fill(QWEN3_4B, folder)
    (folder / "model-00001-of-00003.safetensors").unlink()
    downloader = FakeDownloader()

    download_model(tmp_path, downloader)

    assert downloader.calls == [
        (QWEN3_4B.repo_id, QWEN3_4B.revision, ["model-00001-of-00003.safetensors"])
    ]


def test_hub_downloader_passes_the_pinned_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    fake_hub = SimpleNamespace(
        hf_hub_download=lambda *args, **kwargs: calls.append((args, kwargs)),
        snapshot_download=lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    HubDownloader().download_files(SKYRL_QUESTIONS, ["train.parquet"], tmp_path)
    HubDownloader().download_snapshot(QWEN3_4B, ["config.json"], tmp_path)

    assert calls == [
        (
            (SKYRL_QUESTIONS.repo_id, "train.parquet"),
            {
                "repo_type": "dataset",
                "revision": SKYRL_QUESTIONS.revision,
                "local_dir": tmp_path,
            },
        ),
        (
            (QWEN3_4B.repo_id,),
            {
                "repo_type": "model",
                "revision": QWEN3_4B.revision,
                "cache_dir": tmp_path,
                "allow_patterns": ["config.json"],
            },
        ),
    ]
