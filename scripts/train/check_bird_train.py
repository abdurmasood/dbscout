"""Checks BIRD train on the pod before training on it.

- The parquet is the one scripts/train/build_bird_train.py wrote on 2026-12-14
  (SHA-256 below): 8,774 questions, all data="bird".
- Every question's database is where SkyRL's text2sql env looks for it:
  <db_path>/bird/train/train_databases/<db_id>/<db_id>.sqlite.
- A random sample of correct SQLs returns rows through skyrl-gym's grader, as at
  build time (every kept question's correct SQL returns at least one row).
- The SQL tool stops a slow query at its time limit: a self-join on BIRD's largest
  table (language_corpus.biwords, 129M rows) must come back as "SQL Timeout".

Needs pyarrow and skyrl-gym, so run it with SkyRL's venv:
    $SKYRL_VENV/bin/python scripts/train/check_bird_train.py \
        $DBSCOUT_DATA/bird_train/train_filtered.parquet $DBSCOUT_DATA/db_files/data
"""

import hashlib
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single
from skyrl_gym.tools.sql import SQLCodeExecutorToolGroup

EXPECTED_SHA256 = "44956096a74e8a141c27056054d40b98983b287b4f787352b88a6e1c257877ae"
EXPECTED_ROWS = 8774
SAMPLE_SIZE = 64
GRADING_TIMEOUT_S = 30  # skyrl_gym calculate_reward_single's default
SLOW_SQL = (
    "SELECT COUNT(*) FROM biwords a JOIN biwords b ON a.occurrences = b.occurrences"
)


def check_rows(parquet: Path, databases: Path) -> list[dict]:
    digest = hashlib.sha256(parquet.read_bytes()).hexdigest()
    assert digest == EXPECTED_SHA256, f"{parquet} has SHA-256 {digest}"
    rows = pq.read_table(parquet).to_pylist()
    assert len(rows) == EXPECTED_ROWS, f"{len(rows)} rows, expected {EXPECTED_ROWS}"
    assert {row["data"] for row in rows} == {"bird"}
    db_ids = {row["db_id"] for row in rows}
    missing = sorted(d for d in db_ids if not (databases / d / f"{d}.sqlite").is_file())
    assert not missing, f"missing databases: {missing}"
    print(f"{len(rows)} rows, {len(db_ids)} databases, none missing", flush=True)
    return rows


def check_gold_sample(rows: list[dict], databases: Path) -> None:
    sample = random.Random(0).sample(rows, SAMPLE_SIZE)
    started = time.monotonic()
    empty = []
    for row in sample:
        db_file = str(databases / row["db_id"] / f"{row['db_id']}.sqlite")
        sql = row["reward_spec"]["ground_truth"]
        if not execute_sql_wrapper_single(db_file, sql, GRADING_TIMEOUT_S, "")[2]:
            empty.append(row["extra_info"]["index"])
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
    databases = Path(argv[1]) / "bird" / "train" / "train_databases"
    rows = check_rows(Path(argv[0]), databases)
    check_gold_sample(rows, databases)
    check_tool_timeout(databases)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
