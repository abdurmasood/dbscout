"""Each training step's per-sample rewards, saved next to SkyRL's batch dump.

SkyRL v0.3.0 drops "rewards" from the batch before it dumps it
(trainer.dump_data_batch, after compute_advantages_and_returns), so the dump holds
only advantages. dbscout's entrypoint therefore writes each sample's final reward and
its prompt's uid to <export_path>/dumped_data/global_step_<N>_scores.json, and this
module reads them back: the share of exact answers and of tied GRPO groups per step.
Pure apart from the JSON file; no torch.
"""

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from dbscout.gym.scoring import EXACT_SCORE, FORMAT_SCORE

_FILE = re.compile(r"global_step_(\d+)_scores\.json$")


@dataclass(frozen=True)
class StepScores:
    """The rewards of one training batch, one per sample, with each sample's prompt.

    Attributes:
        step: The training step.
        scores: Each sample's final reward, in batch order.
        uids: Each sample's prompt id; a prompt's samples share it (one GRPO group).
    """

    step: int
    scores: tuple[float, ...]
    uids: tuple[str, ...]

    def __post_init__(self) -> None:
        if len(self.scores) != len(self.uids) or not self.scores:
            raise ValueError(f"{len(self.scores)} scores for {len(self.uids)} uids")

    @property
    def exact_rate(self) -> float:
        """Share of samples whose answer is exact (1.0)."""
        return sum(s == EXACT_SCORE for s in self.scores) / len(self.scores)

    def groups(self) -> list[list[float]]:
        """Scores grouped by uid, in order of each uid's first sample."""
        grouped: dict[str, list[float]] = {}
        for uid, score in zip(self.uids, self.scores):
            grouped.setdefault(uid, []).append(score)
        return list(grouped.values())

    @property
    def tied_share(self) -> float:
        """Share of groups whose samples all scored the same."""
        groups = self.groups()
        return sum(len(set(g)) == 1 for g in groups) / len(groups)

    @property
    def partial_samples(self) -> int:
        """Samples scored strictly between 0 and 1: gym v1's near misses."""
        return sum(0 < s < EXACT_SCORE for s in self.scores)

    @property
    def format_samples(self) -> int:
        """Samples scored -1."""
        return sum(s == FORMAT_SCORE for s in self.scores)

    def to_json(self) -> str:
        return json.dumps(
            {"step": self.step, "scores": list(self.scores), "uids": list(self.uids)}
        )


def step_scores(
    step: int, sample_rewards: Sequence[float], uids: Sequence[str], pad_size: int
) -> StepScores:
    """A batch's scores, without the padding rows SkyRL may append after the uids.

    Args:
        step: The training step.
        sample_rewards: Each row's reward summed over its tokens (SkyRL puts a
            sample's whole reward on one token), padding rows included.
        uids: The real samples' prompt ids.
        pad_size: Padding rows at the end of the batch.

    Raises:
        ValueError: If the rows, minus padding, don't match the uids.
    """
    real = len(sample_rewards) - pad_size
    if real != len(uids):
        raise ValueError(f"{real} unpadded rows for {len(uids)} uids")
    return StepScores(
        step, tuple(float(r) for r in sample_rewards[:real]), tuple(map(str, uids))
    )


def save(scores: StepScores, folder: Path) -> Path:
    """Writes global_step_<N>_scores.json into folder, which is created if missing."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"global_step_{scores.step}_scores.json"
    path.write_text(scores.to_json() + "\n")
    return path


def load_all(folder: Path) -> list[StepScores]:
    """Reads every step's scores file in folder, in step order."""
    found = sorted(
        (int(match.group(1)), path)
        for path in folder.iterdir()
        if (match := _FILE.search(path.name))
    )
    return [_load(path) for _, path in found]


def _load(path: Path) -> StepScores:
    data = json.loads(path.read_text())
    return StepScores(data["step"], tuple(data["scores"]), tuple(data["uids"]))


TSV_HEADER = (
    "step\tsamples\texact_rate\tgroups\ttied_share\tpartial_samples\tformat_samples"
)


def tsv_rows(steps: Iterable[StepScores]) -> list[str]:
    """One TSV line per step, under TSV_HEADER."""
    return [
        f"{s.step}\t{len(s.scores)}\t{s.exact_rate:.4f}\t{len(s.groups())}"
        f"\t{s.tied_share:.4f}\t{s.partial_samples}\t{s.format_samples}"
        for s in steps
    ]
