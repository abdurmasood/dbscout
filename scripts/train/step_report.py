"""Per-step exact-answer rate and tied-group share, and run 6's stop rule.

Reads the global_step_<N>_scores.json files that dbscout's entrypoint writes next to
SkyRL's batch dumps (dbscout.gym.step_scores), prints one TSV line per step, then
the stop checks (dbscout.gym.stop_rule) that the steps so far allow. Runs with
dbscout's environment or SkyRL's venv (PYTHONPATH=<repo>/src); no torch.

    python scripts/train/step_report.py $RUN_DIR/exports/dumped_data > step_scores.tsv
"""

import argparse
import sys
from pathlib import Path

from dbscout.gym import step_scores, stop_rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("dumps", type=Path, help="SkyRL's dumped_data folder")
    args = parser.parse_args()

    steps = step_scores.load_all(args.dumps)
    print(step_scores.TSV_HEADER)
    print("\n".join(step_scores.tsv_rows(steps)))
    rates = {s.step: s.exact_rate for s in steps}
    for at_step in stop_rule.WINDOWS:
        if at_step not in rates:
            continue
        result = stop_rule.check(rates, at_step)
        print(
            f"# check at step {at_step}: D = {result.difference:+.2f} points "
            f"(standard error {result.standard_error:.2f}; per-step std over "
            f"steps 1-10 {result.baseline_std:.2f}) -> {result.decision}",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
