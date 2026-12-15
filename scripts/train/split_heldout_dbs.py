"""Holds back whole BIRD train databases from the learnable questions.

Picks the held-out databases with a fixed seed (dbscout.gym.db_split), writes all
their questions to one parquet and every other question to the training parquet,
both with the source's columns, in source order. Prints both files' SHA-256, each
held-out database's question count and the base model's exact-answer rate on each
from the screen. Refuses to overwrite either output.

    uv run --with pyarrow python scripts/train/split_heldout_dbs.py \
        ~/data/bird_train/train_learnable.parquet \
        ~/data/bird_train/train_minus_heldout_dbs.parquet \
        ~/data/bird_train/heldout_dbs.parquet --seed 20261215 \
        --screen runs/bird-train-screen-20261215/selected/per_question.jsonl
"""

import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

from dbscout.gym.db_split import HeldoutRule, split_by_database
from dbscout.gym.repeat_split import read_screen_exact, screen_exact_rate

# train_learnable.parquet from scripts/train/select_learnable.py (2026-12-15).
SOURCE_SHA256 = "edc5771bae3b0a046bf9c4b71b7a3634942022bcaa6732d7339bca4d6c417213"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("source", type=Path, help="train_learnable.parquet")
    parser.add_argument("train_out", type=Path)
    parser.add_argument("heldout_out", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--screen", type=Path, required=True, help="per_question.jsonl")
    args = parser.parse_args()
    for out in (args.train_out, args.heldout_out):
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
    if (digest := sha256(args.source)) != SOURCE_SHA256:
        raise ValueError(f"{args.source} has SHA-256 {digest}, not {SOURCE_SHA256}")

    table = pq.read_table(args.source)
    db_ids = table.column("db_id").to_pylist()
    indices = [info["index"] for info in table.column("extra_info").to_pylist()]
    rule = HeldoutRule()
    split = split_by_database(db_ids, rule, args.seed)
    screen = read_screen_exact(args.screen.open(encoding="utf-8"))

    report: dict = {"source": str(args.source), "seed": args.seed, "rule": vars(rule)}
    for name, positions, out in (
        ("train", split.train, args.train_out),
        ("heldout", split.heldout, args.heldout_out),
    ):
        pq.write_table(table.take(list(positions)), out)
        report[name] = {
            "file": str(out),
            "rows": len(positions),
            "databases": len({db_ids[p] for p in positions}),
            "sha256": sha256(out),
            "base_exact_rate": screen_exact_rate(
                [indices[p] for p in positions], screen
            ),
        }
    report["heldout_databases"] = {
        db: {
            "questions": sum(db_ids[p] == db for p in split.heldout),
            "base_exact_rate": screen_exact_rate(
                [indices[p] for p in split.heldout if db_ids[p] == db], screen
            ),
        }
        for db in sorted(split.heldout_databases)
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
