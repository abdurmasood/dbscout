"""Drops training questions the base model answers right in all or none of its samples.

Applies dbscout.gym.question_filter to a training parquet, given a pass-rate file
(JSON Lines: {"index": <extra_info.index>, "passes": k, "samples": n}) measured with
the base model. With --only-measured, rows without a pass rate are left out first,
so a file measured on a sample of the questions yields a training set of that sample.

Needs dbscout's environment plus pyarrow, which dbscout does not depend on:
    uv run --with pyarrow python scripts/train/filter_by_pass_rate.py \
        ~/data/bird_train/train_filtered.parquet pass_rates.jsonl \
        ~/data/bird_train/train_mixed.parquet --only-measured
"""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dbscout.gym.question_filter import filter_questions, load_pass_rates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("train", type=Path, help="training parquet")
    parser.add_argument("pass_rates", type=Path, help="pass-rate JSON Lines")
    parser.add_argument("output", type=Path, help="parquet to write")
    parser.add_argument(
        "--only-measured", action="store_true", help="drop rows with no pass rate"
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    table = pq.read_table(args.train)
    rates = load_pass_rates(args.pass_rates)
    rows = table.to_pylist()
    if args.only_measured:
        rows = [row for row in rows if row["extra_info"]["index"] in rates]
    result = filter_questions(rows, rates)
    pq.write_table(pa.Table.from_pylist(result.kept, schema=table.schema), args.output)
    print(
        f"{len(rows)} questions: kept {len(result.kept)}, dropped "
        f"{result.all_right} answered right in every sample and "
        f"{result.all_wrong} in none"
    )


if __name__ == "__main__":
    main()
