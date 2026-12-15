"""Checks BIRD train on the pod before training on it.

- The parquet is one of the known BIRD train files (SHA-256 and row count below):
  train_filtered.parquet from scripts/train/build_bird_train.py (2026-12-14),
  train_learnable.parquet from scripts/train/select_learnable.py (2026-12-15), or
  run 7's train_repeat650.parquet and heldout200.parquet from
  scripts/train/split_repeat.py (2026-12-15), or run 8's
  train_minus_heldout_dbs.parquet and heldout_dbs.parquet from
  scripts/train/split_heldout_dbs.py (2026-12-15); all data="bird". Or option B's
  Spider train_spider.parquet from scripts/train/build_spider_train.py
  (2026-12-15); all data="spider". Or option B's merged training file from
  scripts/train/merge_train_sets.py (BIRD and Spider rows together).
- Every question's database is where SkyRL's text2sql env looks for it:
  <db_path>/bird/train/train_databases/<db_id>/<db_id>.sqlite for BIRD,
  <db_path>/spider/database/<db_id>/<db_id>.sqlite for Spider.
- A random sample of correct SQLs returns rows through skyrl-gym's grader, as at
  build time (every kept question's correct SQL returns at least one row).
- For BIRD, the SQL tool stops a slow query at its time limit: a self-join on BIRD's
  largest table (language_corpus.biwords, 129M rows) must come back as "SQL Timeout".

Needs pyarrow and skyrl-gym, so run it with SkyRL's venv:
    $SKYRL_VENV/bin/python scripts/train/check_bird_train.py \
        $BIRD_TRAIN_FILE $DBSCOUT_DATA/db_files/data
"""

import hashlib
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single
from skyrl_gym.tools.sql import SQLCodeExecutorToolGroup

# SHA-256 -> rows of each known BIRD train file.
KNOWN_FILES = {
    # train_filtered.parquet
    "44956096a74e8a141c27056054d40b98983b287b4f787352b88a6e1c257877ae": 8774,
    # train_learnable.parquet: the questions the base model's 5 samples score
    # differently under gym v1 (runs/bird-train-screen-20261215/)
    "edc5771bae3b0a046bf9c4b71b7a3634942022bcaa6732d7339bca4d6c417213": 2487,
    # train_repeat650.parquet and heldout200.parquet: two disjoint random sets of
    # train_learnable.parquet's rows, seed 20261215
    "3883954e4a6226195517cb87276563ae5789f83b380e9c799603578fe821f38c": 650,
    "6a4f998b8b29417bd598fdad832a32de19589b690497eaed2f2042f662ebce6b": 200,
    # train_minus_heldout_dbs.parquet and heldout_dbs.parquet: train_learnable.parquet
    # split by database, 10 databases held out, seed 20261215
    "40eebfe8cb39403d13c4a0ec63d3afd1db3318a732db80f1b55705ceea043836": 2283,
    "d288ab9b9ef85910bc890c998dbe901fa17b95f7a4355e8090e13ce66ccd0447": 204,
    # train_spider.parquet: Spider train without leaky databases or bad gold SQL
    "2834a20aff3da667af6049aea2fda731d81a7ebc4467c8af2252ac7e04cb4d92": 6557,
    # train_bird_spider.parquet: train_minus_heldout_dbs.parquet plus the Spider
    # questions the pilot and full screens kept (80 + 1,142), merge_train_sets.py
    "f36f033c6a27da457e8c04ffac6059beb1835353e1180173a5236da2a53e0428": 3505,
}
# Where SkyRL's text2sql env reads each data set's databases, under db_path.
DATABASE_FOLDERS = {"bird": "bird/train/train_databases", "spider": "spider/database"}
SAMPLE_SIZE = 64
GRADING_TIMEOUT_S = 30  # skyrl_gym calculate_reward_single's default
SLOW_SQL = (
    "SELECT COUNT(*) FROM biwords a JOIN biwords b ON a.occurrences = b.occurrences"
)


def db_file(db_path: Path, row: dict) -> Path:
    folder = db_path / DATABASE_FOLDERS[row["data"]] / row["db_id"]
    return folder / f"{row['db_id']}.sqlite"


def check_rows(parquet: Path, db_path: Path) -> list[dict]:
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert digest in KNOWN_FILES, f"{parquet} has unknown SHA-256 {digest}"
    rows = pq.read_table(parquet).to_pylist()
    expected_rows = KNOWN_FILES[digest]
    assert len(rows) == expected_rows, f"{len(rows)} rows, expected {expected_rows}"
    for data in sorted({row["data"] for row in rows}):
        of_data = [row for row in rows if row["data"] == data]
        db_ids = {row["db_id"] for row in of_data}
        missing = sorted(
            {row["db_id"] for row in of_data if not db_file(db_path, row).is_file()}
        )
        assert not missing, f"missing {data} databases: {missing}"
        print(
            f"{len(of_data)} {data} rows, {len(db_ids)} databases, none missing",
            flush=True,
        )
    return rows


def check_gold_sample(rows: list[dict], db_path: Path) -> None:
    sample = random.Random(0).sample(rows, SAMPLE_SIZE)
    started = time.monotonic()
    empty = []
    for row in sample:
        sql = row["reward_spec"]["ground_truth"]
        result = execute_sql_wrapper_single(
            str(db_file(db_path, row)), sql, GRADING_TIMEOUT_S, ""
        )
        if not result[2]:
            empty.append((row["data"], row["extra_info"]["index"]))
    elapsed = time.monotonic() - started
    assert not empty, f"correct SQL returned no rows or failed: {empty}"
    print(
        f"{SAMPLE_SIZE} sampled correct SQLs return rows ({elapsed:.1f} s)", flush=True
    )


def check_tool_timeout(databases: Path) -> None:
    started = time.monotonic()
    observation = SQLCodeExecutorToolGroup(db_file_path=str(databases)).sql(
        "language_corpus", SLOW_SQL, 3
    )
    elapsed = time.monotonic() - started
    assert "SQL Timeout" in observation, observation[:200]
    print(f"SQL tool stopped a slow query after {elapsed:.1f} s", flush=True)


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("\n".join(__doc__.strip().splitlines()[-3:]), file=sys.stderr)
        return 2
    db_path = Path(argv[1])
    rows = check_rows(Path(argv[0]), db_path)
    check_gold_sample(rows, db_path)
    if any(row["data"] == "bird" for row in rows):
        check_tool_timeout(db_path / DATABASE_FOLDERS["bird"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
