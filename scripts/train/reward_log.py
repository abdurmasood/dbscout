"""Extracts the average training reward per step from a SkyRL training log.

SkyRL's trainer logs one line per training step (skyrl/train/trainer.py,
postprocess_generator_output) of the form

    reward/avg_pass_at_5: 0.41, reward/avg_raw_reward: -0.12, reward/mean_positive_reward: 0.3

It carries no step number, so steps are numbered in the order the lines appear.
Point this at one training attempt's log: a resumed run starts a new log.

Standard library only, so it runs with any python3 on the pod.

Usage: python3 reward_log.py train.log > rewards.tsv
"""

import re
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

_ANSI_ESCAPE = re.compile(r"\x1b\[[0-9;]*m")
_NUMBER = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan)"
_REWARD_LINE = re.compile(
    rf"reward/avg_pass_at_(\d+): {_NUMBER}, "
    rf"reward/avg_raw_reward: {_NUMBER}, "
    rf"reward/mean_positive_reward: {_NUMBER}"
)

HEADER = "step\tavg_raw_reward\tavg_pass_at_n\tmean_positive_reward\tn"


@dataclass(frozen=True)
class StepReward:
    """Rewards over one training batch (all prompts times n samples).

    Attributes:
        step: 1 for the first training step in the log.
        avg_raw_reward: Mean reward: 1.0 correct, 0.0 wrong, -1.0 bad format.
        avg_pass_at_n: Share of prompts with at least one positive sample.
        mean_positive_reward: Mean of the positive rewards.
        n: Samples per prompt.
    """

    step: int
    avg_raw_reward: float
    avg_pass_at_n: float
    mean_positive_reward: float
    n: int

    def tsv(self) -> str:
        return (
            f"{self.step}\t{self.avg_raw_reward:.4f}\t{self.avg_pass_at_n:.4f}"
            f"\t{self.mean_positive_reward:.4f}\t{self.n}"
        )


def parse_rewards(lines: Iterable[str]) -> Iterator[StepReward]:
    """Yields one StepReward per reward line, ignoring everything else."""
    step = 0
    for line in lines:
        match = _REWARD_LINE.search(_ANSI_ESCAPE.sub("", line))
        if match:
            step += 1
            n, pass_at_n, raw, positive = match.groups()
            yield StepReward(
                step, float(raw), float(pass_at_n), float(positive), int(n)
            )


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8", errors="replace") as log:
        print(HEADER)
        for reward in parse_rewards(log):
            print(reward.tsv())
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
