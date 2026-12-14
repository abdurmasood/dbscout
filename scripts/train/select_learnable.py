"""Keeps the screened training questions whose samples don't all score the same.

Reads score_groups.py's rescored.jsonl (every sample's gym v1 score) for a screen of
the pool parquet, and sorts each question by dbscout.gym.screen's kinds. Writes:

- OUTPUT_DIR/per_question.jsonl: per question, its extra_info.index, exact passes
  of n, the n gym v1 scores and its kind.
- OUTPUT_DIR/screen_counts.json: questions per kind, and how many were kept.
- TRAIN_OUT: the kept rows of the pool, with the pool's columns, in pool order.

    uv run --with pyarrow python scripts/train/select_learnable.py \
        runs/<screen>/shards/pool.parquet runs/<screen>/scored/rescored.jsonl \
        runs/<screen>/selected ~/data/bird_train/train_learnable.parquet --samples 5
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from dbscout.data.questions import examples_from_rows
from dbscout.gym.screen import LEARNABLE, count_kinds, screened_questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pool", type=Path, help="the screened pool parquet")
    parser.add_argument("rescored", type=Path, help="score_groups.py's rescored.jsonl")
    parser.add_argument(
        "output_dir", type=Path, help="folder for the per-question results"
    )
    parser.add_argument("train_out", type=Path, help="parquet of the kept questions")
    parser.add_argument("--samples", type=int, required=True)
    args = parser.parse_args()
    if args.train_out.exists():
        raise FileExistsError(f"refusing to overwrite {args.train_out}")
    args.output_dir.mkdir(parents=True, exist_ok=False)

    pool = pq.read_table(args.pool)
    rows = pool.to_pylist()
    index_of = {
        example.id: row["extra_info"]["index"]
        for example, row in zip(examples_from_rows(rows), rows)
    }
    scores = {}
    for line in args.rescored.open(encoding="utf-8"):
        row = json.loads(line)
        scores[row["example_id"]] = row["gym"]
    questions = screened_questions(scores, index_of, args.samples)

    with (args.output_dir / "per_question.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(q.to_dict()) + "\n" for q in questions)
    counts = count_kinds(questions) | {"questions": len(questions)}
    (args.output_dir / "screen_counts.json").write_text(
        json.dumps(counts, indent=2) + "\n"
    )
    kept = [position for position, q in enumerate(questions) if q.kind in LEARNABLE]
    pq.write_table(pool.take(kept), args.train_out)
    print(json.dumps(counts, indent=2))
    print(f"kept {len(kept)} of {len(questions)} -> {args.train_out}")


if __name__ == "__main__":
    main()
