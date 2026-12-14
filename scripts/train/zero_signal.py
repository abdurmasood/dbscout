"""Counts, per training step, the GRPO groups that give no learning signal.

A group is one prompt's n samples. When all n get the same reward, GRPO's advantage
(reward minus the group mean, over the group std) is 0 for every sample, so the
group adds nothing to the policy gradient.

Reads the batches SkyRL dumps with trainer.dump_data_batch=true
(<export_path>/dumped_data/global_step_<N>_training_input.pkl, written in
skyrl/train/trainer.py after compute_advantages_and_returns). By then the rewards
and uids are gone, but "advantages" holds each sample's advantage broadcast over its
response tokens, and the samples of one prompt are consecutive
(skyrl/train/generators/utils.py, prepare_generator_input).

Unpickling needs SkyRL's classes, so run it with SkyRL's venv on the pod:
    $SKYRL_VENV/bin/python scripts/train/zero_signal.py \
        $RUN_DIR/exports/dumped_data 5 > $RUN_DIR/zero_signal.tsv
"""

import pickle
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

HEADER = "step\tgroups\tzero_signal_groups\tzero_signal_share\tmax_group_mean_abs"
# Advantages of a tied group are exactly 0; float noise in a non-tied one is far larger.
_ZERO = 1e-6
_DUMP_NAME = re.compile(r"global_step_(\d+)_training_input\.pkl$")


@dataclass(frozen=True)
class StepSignal:
    """Zero-signal groups in one training batch.

    Attributes:
        step: The training step the batch was used for.
        groups: Prompts in the batch.
        zero_signal_groups: Prompts whose n samples all have advantage 0.
        max_group_mean_abs: Largest |mean advantage| over the groups: about 0 if
            the samples really are grouped n by n, since GRPO centers each group.
    """

    step: int
    groups: int
    zero_signal_groups: int
    max_group_mean_abs: float

    def tsv(self) -> str:
        share = self.zero_signal_groups / self.groups
        return (
            f"{self.step}\t{self.groups}\t{self.zero_signal_groups}\t{share:.4f}"
            f"\t{self.max_group_mean_abs:.2e}"
        )


def step_signal(step: int, sample_advantages: Sequence[float], n: int) -> StepSignal:
    """Groups consecutive samples n by n and counts the groups with no signal.

    Raises:
        ValueError: If the sample count is not a multiple of n.
    """
    if len(sample_advantages) % n:
        raise ValueError(f"{len(sample_advantages)} samples is not a multiple of {n}")
    groups = [
        sample_advantages[start : start + n]
        for start in range(0, len(sample_advantages), n)
    ]
    zero = sum(all(abs(a) < _ZERO for a in group) for group in groups)
    mean_abs = max(abs(sum(group) / n) for group in groups)
    return StepSignal(step, len(groups), zero, mean_abs)


def sample_advantages(dump: Path) -> list[float]:
    """Each sample's advantage: the largest-magnitude value over its tokens."""
    with dump.open("rb") as file:
        # Safe: SkyRL's own dump, written by this run on the same pod.
        batch = pickle.load(file)
    advantages = batch["advantages"]
    peak = advantages.abs().argmax(dim=1, keepdim=True)
    return advantages.gather(1, peak).squeeze(1).tolist()


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("\n".join(__doc__.strip().splitlines()[-3:]), file=sys.stderr)
        return 2
    folder, n = Path(argv[0]), int(argv[1])
    dumps = sorted(
        (int(match.group(1)), path)
        for path in folder.iterdir()
        if (match := _DUMP_NAME.search(path.name))
    )
    print(HEADER)
    for step, dump in dumps:
        print(step_signal(step, sample_advantages(dump), n).tsv(), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
