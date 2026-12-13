"""Where setup puts files: one data folder, plus the Hugging Face cache for the model."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from dbscout.setup.pins import PinnedRepo

DATA_DIR_ENV_VAR = "DBSCOUT_DATA"
DEFAULT_DATA_DIR = "~/data/sql"


@dataclass(frozen=True)
class DataLayout:
    """Paths under the data folder, in the layout SkyRL's docs use.

    Attributes:
        root: The data folder; holds SkyRL's train.parquet and validation.parquet.
    """

    root: Path

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> "DataLayout":
        """Reads the data folder from DBSCOUT_DATA, defaulting to ~/data/sql."""
        configured = environ.get(DATA_DIR_ENV_VAR) or DEFAULT_DATA_DIR
        return cls(Path(configured).expanduser().absolute())

    @property
    def db_files(self) -> Path:
        """Holds OmniSQL's data.zip and what is unzipped from it."""
        return self.root / "db_files"

    @property
    def data_zip(self) -> Path:
        return self.db_files / "data.zip"

    @property
    def unzipped(self) -> Path:
        """The archive's top-level data/ folder once unzipped."""
        return self.db_files / "data"

    @property
    def bird_dev_dir(self) -> Path:
        return self.unzipped / "bird" / "dev_20240627"

    @property
    def bird_dev_json(self) -> Path:
        """BIRD's dev.json: questions, hints and correct SQL."""
        return self.bird_dev_dir / "dev.json"

    @property
    def bird_dev_databases(self) -> Path:
        return self.bird_dev_dir / "dev_databases"

    @property
    def omnisql_dev_json(self) -> Path:
        """OmniSQL's dev_bird.json: the same questions with schema text."""
        return self.unzipped / "dev_bird.json"

    @property
    def bird_dev_root(self) -> Path:
        """The database root to pass to SkyRL when scoring BIRD dev."""
        return self.db_files / "bird_dev_root"


def hub_cache_dir(environ: Mapping[str, str] = os.environ) -> Path:
    """Finds the Hugging Face cache the same way huggingface_hub does."""
    if hub_cache := environ.get("HF_HUB_CACHE"):
        return Path(hub_cache).expanduser().absolute()
    if hf_home := environ.get("HF_HOME"):
        return Path(hf_home).expanduser().absolute() / "hub"
    cache_home = environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(cache_home).expanduser().absolute() / "huggingface" / "hub"


def snapshot_dir(hub_cache: Path, repo: PinnedRepo) -> Path:
    """The cache folder holding a repo's files at its pinned revision."""
    folder_name = f"{repo.repo_type.value}s--{repo.repo_id.replace('/', '--')}"
    return hub_cache / folder_name / "snapshots" / repo.revision
