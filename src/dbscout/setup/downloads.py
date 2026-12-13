"""Downloads the pinned datasets and model, skipping files already present."""

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from dbscout.setup.disk import SpaceNeed, check_free_space, format_gb
from dbscout.setup.errors import IncompleteDownloadError
from dbscout.setup.paths import DataLayout, snapshot_dir
from dbscout.setup.pins import (
    OMNISQL_DATABASES,
    QWEN3_4B,
    SKYRL_QUESTIONS,
    PinnedFile,
    PinnedRepo,
)


class Downloader(Protocol):
    """Fetches files of a pinned repo. Tests pass a fake instead of the Hub."""

    def download_files(
        self, repo: PinnedRepo, filenames: Sequence[str], local_dir: Path
    ) -> None:
        """Downloads files into a plain folder, keeping their repo paths."""
        ...

    def download_snapshot(
        self, repo: PinnedRepo, filenames: Sequence[str], hub_cache: Path
    ) -> None:
        """Downloads files into the Hugging Face cache, where model loaders look."""
        ...


class HubDownloader:
    """Downloads from the Hugging Face Hub at each repo's pinned revision."""

    def download_files(
        self, repo: PinnedRepo, filenames: Sequence[str], local_dir: Path
    ) -> None:
        """Downloads files into local_dir with hf_hub_download."""
        # Imported here: only the download steps need huggingface_hub (see justfile).
        from huggingface_hub import hf_hub_download

        for filename in filenames:
            hf_hub_download(
                repo.repo_id,
                filename,
                repo_type=repo.repo_type.value,
                revision=repo.revision,
                local_dir=local_dir,
            )

    def download_snapshot(
        self, repo: PinnedRepo, filenames: Sequence[str], hub_cache: Path
    ) -> None:
        """Downloads files into hub_cache with snapshot_download."""
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo.repo_id,
            repo_type=repo.repo_type.value,
            revision=repo.revision,
            cache_dir=hub_cache,
            allow_patterns=list(filenames),
        )


def missing_files(repo: PinnedRepo, folder: Path) -> list[PinnedFile]:
    """Lists the repo's files that are absent from folder or the wrong size."""
    return [
        pinned
        for pinned in repo.files
        if not _is_complete(folder / pinned.name, pinned.size)
    ]


def data_targets(layout: DataLayout) -> list[tuple[PinnedRepo, Path]]:
    """Pairs each dataset with the folder it downloads into."""
    return [(SKYRL_QUESTIONS, layout.root), (OMNISQL_DATABASES, layout.db_files)]


def data_space_needs(layout: DataLayout) -> list[SpaceNeed]:
    """Bytes the data step still has to download."""
    return [
        SpaceNeed(folder, _total_size(missing_files(repo, folder)))
        for repo, folder in data_targets(layout)
    ]


def model_space_need(hub_cache: Path) -> SpaceNeed:
    """Bytes the model step still has to download."""
    missing = missing_files(QWEN3_4B, snapshot_dir(hub_cache, QWEN3_4B))
    return SpaceNeed(hub_cache, _total_size(missing))


def download_data(layout: DataLayout, downloader: Downloader) -> None:
    """Downloads SkyRL's questions and OmniSQL's databases into the data folder.

    Raises:
        InsufficientSpaceError: Before downloading anything, if the disk is short.
        IncompleteDownloadError: If a file is still missing after its download.
    """
    check_free_space(data_space_needs(layout))
    for repo, folder in data_targets(layout):
        missing = missing_files(repo, folder)
        if _announce(repo, folder, missing):
            downloader.download_files(repo, [f.name for f in missing], folder)
            _confirm_complete(repo, folder)


def download_model(hub_cache: Path, downloader: Downloader) -> None:
    """Downloads Qwen3-4B into the Hugging Face cache.

    Raises:
        InsufficientSpaceError: Before downloading anything, if the disk is short.
        IncompleteDownloadError: If a file is still missing after the download.
    """
    check_free_space([model_space_need(hub_cache)])
    folder = snapshot_dir(hub_cache, QWEN3_4B)
    missing = missing_files(QWEN3_4B, folder)
    if _announce(QWEN3_4B, folder, missing):
        downloader.download_snapshot(QWEN3_4B, [f.name for f in missing], hub_cache)
        _confirm_complete(QWEN3_4B, folder)


def _announce(repo: PinnedRepo, folder: Path, missing: list[PinnedFile]) -> bool:
    if not missing:
        print(f"{repo.label}: complete in {folder}, skipping", flush=True)
        return False
    print(
        f"{repo.label}: downloading {len(missing)} file(s), "
        f"{format_gb(_total_size(missing))}, to {folder}",
        flush=True,
    )
    return True


def _confirm_complete(repo: PinnedRepo, folder: Path) -> None:
    still_missing = missing_files(repo, folder)
    if still_missing:
        names = ", ".join(f.name for f in still_missing)
        raise IncompleteDownloadError(
            f"{repo.label}: missing or wrong size after download: {names}"
        )


def _is_complete(path: Path, size: int) -> bool:
    return path.is_file() and path.stat().st_size == size


def _total_size(files: Sequence[PinnedFile]) -> int:
    return sum(pinned.size for pinned in files)
