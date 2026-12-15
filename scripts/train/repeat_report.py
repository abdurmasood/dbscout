"""Per-step T and tied share, H per eval, and the stop check (run 7's or run 8's).

Reads the global_step_<N>_scores.json files dbscout's entrypoint writes beside
SkyRL's batch dumps (dbscout.gym.step_scores) and SkyRL's eval dumps
(dumped_evals/global_step_<N>_evals/<data_source>.jsonl), and writes to OUT:

- step_scores.tsv: per step, T (exact_rate) and the tied-group share.
- heldout.tsv: per eval, H (the share of held-back samples that are exact).
- stop_check.txt: with --rule repeat (run 7), the round-30 check
  (dbscout.gym.repeat_rule), once steps 1-30 and the evals at steps 0 and 30 exist.
  With --rule heldout-db (run 8), one line per eval after step 0, each compared with
  step 0's (dbscout.gym.heldout_db_rule); the decisions at steps 20 and 30 count.

Runs with dbscout's environment or SkyRL's venv (PYTHONPATH=<repo>/src); no torch.

    python scripts/train/repeat_report.py $RUN_DIR/exports OUT [--rule heldout-db]
"""

import argparse
import re
from pathlib import Path

from dbscout.gym import heldout_db_rule, repeat_rule, step_scores

_EVAL_DIR = re.compile(r"global_step_(\d+)_evals$")


def read_evals(evals: Path, data_source: str) -> dict[int, dict[int, list[float]]]:
    """Held-back rewards per question, per eval step."""
    found = {}
    for folder in evals.iterdir() if evals.is_dir() else ():
        match = _EVAL_DIR.search(folder.name)
        dump = folder / f"{data_source}.jsonl"
        if match and dump.is_file():
            with dump.open(encoding="utf-8") as lines:
                found[int(match.group(1))] = repeat_rule.heldout_scores(lines)
    return dict(sorted(found.items()))


def write_heldout_db_checks(
    evals: dict[int, dict[int, list[float]]], out: Path
) -> None:
    """One held-out-database check line per eval after step 0's, if step 0 exists."""
    if 0 not in evals:
        return
    lines = []
    for step in sorted(s for s in evals if s > 0):
        result = heldout_db_rule.check(step, evals[0], evals[step])
        lines.append(
            f"check at step {step}: dH = {result.d_heldout:+.2f} points "
            f"(SE {result.d_heldout_se:.2f}, paired by question) -> {result.decision}"
        )
    out.write_text("".join(f"{line}\n" for line in lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("exports", type=Path, help="SkyRL's export_path")
    parser.add_argument("out", type=Path, help="folder for the three files")
    parser.add_argument("--data-source", default="bird", help="the eval set's name")
    parser.add_argument("--rule", choices=("repeat", "heldout-db"), default="repeat")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    steps = step_scores.load_all(args.exports / "dumped_data")
    rows = step_scores.tsv_rows(steps)
    (args.out / "step_scores.tsv").write_text(
        "\n".join([step_scores.TSV_HEADER, *rows]) + "\n"
    )
    evals = read_evals(args.exports / "dumped_evals", args.data_source)
    heldout_rows = [
        f"{step}\t{len(scores)}\t{sum(map(len, scores.values()))}"
        f"\t{repeat_rule.exact_rate(scores):.4f}"
        for step, scores in evals.items()
    ]
    (args.out / "heldout.tsv").write_text(
        "\n".join(["step\tquestions\tsamples\texact_rate", *heldout_rows]) + "\n"
    )
    print("\n".join(rows[-3:] + heldout_rows))

    if args.rule == "heldout-db":
        write_heldout_db_checks(evals, args.out / "stop_check.txt")
        return
    rates = {s.step: s.exact_rate for s in steps}
    at = repeat_rule.CHECK_STEP
    if all(s in rates for s in range(1, at + 1)) and {0, at} <= evals.keys():
        result = repeat_rule.check(rates, evals[0], evals[at])
        line = (
            f"check at step {at}: dT = {result.d_train:+.2f} points "
            f"(SE {result.d_train_se:.2f}), dH = {result.d_heldout:+.2f} points "
            f"(SE {result.d_heldout_se:.2f}, paired by question) -> {result.decision}"
        )
        (args.out / "stop_check.txt").write_text(line + "\n")
        print(line)


if __name__ == "__main__":
    main()
