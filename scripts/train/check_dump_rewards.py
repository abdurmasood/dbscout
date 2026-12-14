"""Checks that a training step's rewards are gym v1's, from its batch dump.

Gym v1 gives near misses scores between 0 and 1, which skyrl-gym never does, and
gives -1 only to an answer with no well-formed <solution>, never to a missing <think>
after an observation. For one step this prints the reward counts from
global_step_<N>_scores.json, then decodes the response of every sample scored -1
(global_step_<N>_training_input.pkl) and counts those that do hold exactly one
closed <solution>: under gym v1 such a sample should be rare (two solutions,
tags inside it, or no <think> block anywhere).

Unpickling needs SkyRL's classes, so run it with SkyRL's venv on the pod:
    PYTHONPATH=src $SKYRL_VENV/bin/python scripts/train/check_dump_rewards.py \
        $RUN_DIR/exports/dumped_data 1 $QWEN3_SNAPSHOT
"""

import argparse
import pickle
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

from dbscout.gym.step_scores import load_all

_SOLUTION = re.compile(r"<solution>.*?</solution>", re.DOTALL)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dumps", type=Path, help="SkyRL's dumped_data folder")
    parser.add_argument("step", type=int)
    parser.add_argument("model", type=Path, help="the model folder, for its tokenizer")
    args = parser.parse_args()

    [scores] = [s for s in load_all(args.dumps) if s.step == args.step]
    counts = Counter(round(s, 4) for s in scores.scores)
    print(
        f"step {args.step}: {len(scores.scores)} samples, {len(scores.groups())} groups"
    )
    print("score counts:", dict(sorted(counts.items())))
    print(f"near misses (0 < score < 1): {scores.partial_samples}")
    print(f"exact rate {scores.exact_rate:.4f}, tied groups {scores.tied_share:.4f}")

    dump = args.dumps / f"global_step_{args.step}_training_input.pkl"
    with dump.open("rb") as file:
        # Safe: SkyRL's own dump, written by this run on this pod.
        batch = pickle.load(file)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sequences, mask = batch["sequences"], batch["response_mask"]
    width = mask.shape[1]
    one_solution = []
    for row, score in enumerate(scores.scores):
        if score != -1.0:
            continue
        response_ids = sequences[row, -width:][mask[row].bool()].tolist()
        text = tokenizer.decode(response_ids)
        if len(_SOLUTION.findall(text)) == 1:
            one_solution.append(row)
    print(
        f"-1 samples: {counts.get(-1.0, 0)}; with exactly one closed <solution>: "
        f"{len(one_solution)} (rows {one_solution[:10]})"
    )


if __name__ == "__main__":
    main()
