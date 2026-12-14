"""Builds BIRD train in SkyRL's parquet format and decides, once, which rows to drop.

Pairs BIRD's train.json with OmniSQL's train_bird.json (dbscout.data.bird_train),
checks that no BIRD dev database or question is in it, runs every correct SQL with
skyrl-gym 0.4.0's own executor (the code that computes rewards), and drops the
questions dbscout.data.bird_train.bird_drop_reason rejects. Writes:

- OUTPUT_DIR/train.parquet: every question, in train.json order.
- OUTPUT_DIR/train_filtered.parquet: the kept questions.
- src/dbscout/data/bird_train_dropped.json: the dropped rows, committed, keyed to
  train.json's SHA-256 so the same rows are dropped wherever it is applied.

The rows have data="bird", so SkyRL reads each database from
<db_path>/bird/train/train_databases/<db_id>/<db_id>.sqlite; BIRD_TRAIN_DIR is the
folder holding train.json and train_databases/.

Needs dbscout's environment plus pyarrow, which dbscout does not depend on:
    uv run --with pyarrow python scripts/train/build_bird_train.py \
        ~/data/bird_train/bird/train ~/data/bird_train/omnisql/train_bird.json \
        ~/data/sql/db_files/data/bird/dev_20240627/dev.json ~/data/bird_train
"""

import argparse
import collections
import hashlib
import importlib.metadata
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.data.bird_train import (
    GoldRun,
    bird_drop_reason,
    build_bird_train_rows,
    find_dev_overlap,
)
from dbscout.data.train_filter import DroppedList, DroppedQuestion, kept_indices

DROPPED_LIST = (
    Path(__file__).resolve().parents[2] / "src/dbscout/data/bird_train_dropped.json"
)
_GRADING_TIMEOUT_S = 30  # skyrl_gym's calculate_reward_single default
_WORKERS = 8

# train.parquet's (SkyRL-SQL-653) columns and types, in its order.
_SCHEMA = pa.schema(
    [
        ("input_seq", pa.string()),
        ("output_seq", pa.string()),
        ("db_id", pa.string()),
        ("sql", pa.string()),
        ("question", pa.string()),
        ("schema", pa.string()),
        ("data", pa.string()),
        ("external_knowledge", pa.string()),
        ("data_source", pa.string()),
        (
            "prompt",
            pa.list_(pa.struct([("content", pa.string()), ("role", pa.string())])),
        ),
        ("env_class", pa.string()),
        (
            "reward_spec",
            pa.struct([("ground_truth", pa.string()), ("method", pa.string())]),
        ),
        ("extra_info", pa.struct([("index", pa.int64()), ("split", pa.string())])),
    ]
)


def run_gold(db_file: str, sql: str) -> GoldRun:
    """Runs one correct SQL as SkyRL's grader does, noting whether it timed out."""
    started = time.monotonic()
    rows = execute_sql_wrapper_single(db_file, sql, _GRADING_TIMEOUT_S, "")[2]
    timed_out = rows is None and time.monotonic() - started >= _GRADING_TIMEOUT_S
    return GoldRun(rows, timed_out)


def run_all_gold(rows: list[dict[str, Any]], databases: Path) -> list[GoldRun]:
    """Runs every correct SQL in parallel, then reruns each timeout alone.

    Running alone confirms a timeout is the query's, not the parallel load's.
    """
    db_files = [str(databases / r["db_id"] / f"{r['db_id']}.sqlite") for r in rows]
    for db_file in set(db_files):
        if not Path(db_file).is_file():
            raise SystemExit(f"missing database: {db_file}")
    sqls = [row["sql"] for row in rows]
    with ProcessPoolExecutor(_WORKERS) as pool:
        runs = list(pool.map(run_gold, db_files, sqls, chunksize=4))
    for index, run in enumerate(runs):
        if run.timed_out:
            runs[index] = run_gold(db_files[index], sqls[index])
    return runs


def write_parquet(rows: list[dict[str, Any]], path: Path) -> None:
    partial = path.with_name(path.name + ".partial")
    pq.write_table(pa.Table.from_pylist(rows, schema=_SCHEMA), partial)
    if pq.read_metadata(partial).num_rows != len(rows):
        partial.unlink()
        raise SystemExit(f"{path}: wrote the wrong number of rows")
    partial.replace(path)


def main(bird_dir: Path, omnisql_json: Path, dev_json: Path, output: Path) -> int:
    train_json = bird_dir / "train.json"
    rows = build_bird_train_rows(
        json.loads(train_json.read_text(encoding="utf-8")),
        json.loads(omnisql_json.read_text(encoding="utf-8")),
    )
    overlap = find_dev_overlap(rows, json.loads(dev_json.read_text(encoding="utf-8")))
    if overlap:
        raise SystemExit(f"BIRD dev overlaps the training set: {overlap}")
    print(
        f"{len(rows)} questions, {len({r['db_id'] for r in rows})} databases; "
        "no BIRD dev database or question among them",
        flush=True,
    )

    runs = run_all_gold(rows, bird_dir / "train_databases")
    dropped = tuple(
        DroppedQuestion(index, row["db_id"], reason)
        for index, (row, run) in enumerate(zip(rows, runs))
        if (reason := bird_drop_reason(row["sql"], run))
    )
    train_sha256 = hashlib.sha256(train_json.read_bytes()).hexdigest()
    decision = DroppedList(train_sha256, len(rows), dropped)
    counts = collections.Counter(d.reason.value for d in dropped)
    kept = kept_indices(decision, train_sha256, [r["db_id"] for r in rows])
    provenance = {
        "about": "Rows of BIRD train.json left out of training: the correct SQL "
        "reads the current date, returns no rows (any empty answer would score 1.0, "
        "SkyRL issue #2451), fails, or runs past the grader's "
        f"{_GRADING_TIMEOUT_S} s timeout. train_sha256 is train.json's. Built by "
        "scripts/train/build_bird_train.py.",
        "dataset": "BIRD train (bird-bench.github.io train.zip)",
        "skyrl_gym": importlib.metadata.version("skyrl-gym"),
        "decided_on": date.today().isoformat(),
        "dropped_by_reason": dict(sorted(counts.items())),
        "kept": decision.expected_kept,
        "kept_databases": len({rows[i]["db_id"] for i in kept}),
    }
    DROPPED_LIST.write_text(decision.to_json(provenance))

    output.mkdir(parents=True, exist_ok=True)
    write_parquet(rows, output / "train.parquet")
    write_parquet([rows[i] for i in kept], output / "train_filtered.parquet")
    print(f"{DROPPED_LIST.name}: {dict(counts)}; kept {len(kept)} of {len(rows)}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "bird_dir", type=Path, help="holds train.json, train_databases/"
    )
    parser.add_argument("omnisql_json", type=Path, help="OmniSQL's train_bird.json")
    parser.add_argument("dev_json", type=Path, help="BIRD's dev.json")
    parser.add_argument("output", type=Path, help="folder for the parquet files")
    args = parser.parse_args()
    sys.exit(
        main(
            args.bird_dir.expanduser(),
            args.omnisql_json.expanduser(),
            args.dev_json.expanduser(),
            args.output.expanduser(),
        )
    )
