"""Exact revisions of everything the baseline downloads.

Revisions are commit hashes, so a later download gets the same bytes as ours even if
the repo changes. Sizes are the Hub's at those commits; a local file of that size is
treated as complete and never downloaded again.
"""

from dataclasses import dataclass
from enum import StrEnum


class RepoType(StrEnum):
    """Hugging Face repo kinds. The values are the Hub's `repo_type` argument."""

    DATASET = "dataset"
    MODEL = "model"


@dataclass(frozen=True)
class PinnedFile:
    """One file of a pinned repo.

    Attributes:
        name: Path inside the repo.
        size: Size in bytes at the pinned revision.
    """

    name: str
    size: int


@dataclass(frozen=True)
class PinnedRepo:
    """A Hugging Face repo at one commit, with the files we use from it.

    Attributes:
        repo_id: e.g. "Qwen/Qwen3-4B".
        repo_type: Dataset or model.
        revision: Full commit hash.
        files: The files we download.
    """

    repo_id: str
    repo_type: RepoType
    revision: str
    files: tuple[PinnedFile, ...]

    @property
    def label(self) -> str:
        """The repo and a short revision, for messages."""
        return f"{self.repo_id}@{self.revision[:8]}"


SKYRL_QUESTIONS = PinnedRepo(
    repo_id="NovaSky-AI/SkyRL-SQL-653-data-newfmt",
    repo_type=RepoType.DATASET,
    revision="7e5e6655320dcc6cc476afe98acfa276aadf8854",
    files=(
        PinnedFile("train.parquet", 4_212_422),
        PinnedFile("validation.parquet", 616_278),
    ),
)

OMNISQL_DATABASES = PinnedRepo(
    repo_id="seeklhy/OmniSQL-datasets",
    repo_type=RepoType.DATASET,
    revision="e1db8bb10ef11f92eacd8d87801d716ba0e9e9be",
    files=(PinnedFile("data.zip", 22_214_530_701),),
)

QWEN3_4B = PinnedRepo(
    repo_id="Qwen/Qwen3-4B",
    repo_type=RepoType.MODEL,
    revision="1cfa9a7208912126459214e8b04321603b3df60c",
    files=(
        PinnedFile(".gitattributes", 1_570),
        PinnedFile("LICENSE", 11_343),
        PinnedFile("README.md", 16_857),
        PinnedFile("config.json", 726),
        PinnedFile("generation_config.json", 239),
        PinnedFile("merges.txt", 1_671_853),
        PinnedFile("model-00001-of-00003.safetensors", 3_957_900_840),
        PinnedFile("model-00002-of-00003.safetensors", 3_987_450_520),
        PinnedFile("model-00003-of-00003.safetensors", 99_630_640),
        PinnedFile("model.safetensors.index.json", 32_819),
        PinnedFile("tokenizer.json", 11_422_654),
        PinnedFile("tokenizer_config.json", 9_732),
        PinnedFile("vocab.json", 2_776_833),
    ),
)
