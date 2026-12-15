"""Merges training parquets into one training file (option B: BIRD plus Spider).

Concatenates the parts in the order given, with the first part's columns, after
dbscout.data.train_merge's checks: same columns, no (data, extra_info.index) pair
twice, and no row on a BIRD dev database (the folders under --bird-dev-databases) or
a held-out database (the db_ids of --heldout). Prints the output's SHA-256, rows and
databases per data set. Refuses to overwrite the output.

    uv run --with pyarrow python scripts/train/merge_train_sets.py \
        ~/data/bird_train/train_bird_spider.parquet \
        ~/data/bird_train/train_minus_heldout_dbs.parquet \
        ~/data/spider/spider_pilot400_learnable.parquet \
        ~/data/spider/spider_rest6157_learnable.parquet \
        --heldout ~/data/bird_train/heldout_dbs.parquet \
        --bird-dev-databases ~/data/sql/db_files/data/bird/dev_20240627/dev_databases
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from dbscout.data.train_merge import merge_training_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("output", type=Path)
    parser.add_argument("parts", type=Path, nargs="+", help="training parquets")
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--bird-dev-databases", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    dev_databases = {path.name for path in args.bird_dev_databases.iterdir()}
    dev_databases = {name for name in dev_databases if not name.startswith(".")}
    heldout = set(pq.read_table(args.heldout, columns=["db_id"]).column(0).to_pylist())
    print(
        f"forbidden: {len(dev_databases)} BIRD dev and {len(heldout)} held-out databases"
    )
    tables = [pq.read_table(part) for part in args.parts]
    merge_training_rows([t.to_pylist() for t in tables], dev_databases | heldout)
    # concat_tables also refuses parts whose arrow schemas differ.
    merged = pa.concat_tables(tables)
    pq.write_table(merged, args.output)

    databases: dict[str, set[str]] = defaultdict(set)
    rows: dict[str, int] = defaultdict(int)
    for data, db_id in zip(
        merged.column("data").to_pylist(),
        merged.column("db_id").to_pylist(),
        strict=True,
    ):
        databases[data].add(db_id)
        rows[data] += 1
    for part, table in zip(args.parts, tables, strict=True):
        print(f"{part}: {table.num_rows} rows")
    for data in sorted(rows):
        print(f"{data}: {rows[data]} rows, {len(databases[data])} databases")
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(f"{args.output}: {merged.num_rows} rows, sha256 {digest}")


if __name__ == "__main__":
    main()
