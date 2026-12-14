"""Decides, once, which SkyRL-SQL-653 training questions to drop, and writes the list.

Runs each question's correct SQL with skyrl-gym 0.4.0's own executor (the code that
computes rewards) and applies dbscout.data.train_filter.drop_reason. The output is
committed, so later runs filter the same rows whatever the date.

Needs dbscout's environment plus pyarrow, which dbscout does not depend on:
    uv run --with pyarrow python scripts/train/decide_dropped.py \
        ~/data/sql/train.parquet ~/data/sql/db_files/data
"""

import collections
import hashlib
import importlib.metadata
import sys
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.data.train_filter import (
    DROPPED_LIST,
    DroppedList,
    DroppedQuestion,
    drop_reason,
)
from dbscout.setup.pins import SKYRL_QUESTIONS

# The roots skyrl_gym/envs/sql/env.py picks from for data="synsql" and "spider".
_ROOTS = {"synsql": "SynSQL-2.5M/databases", "spider": "spider/database"}
_GRADING_TIMEOUT_S = 30  # skyrl_gym's calculate_reward_single default


def find_database(db_root: Path, db_id: str, data: str) -> Path:
    """Finds db_id's file under both roots; it must exist in exactly the one data names.

    train.parquet's data_source column says 'synsql' for every row, so it cannot be
    used; the env uses the data column, which this checks against.
    """
    found = {
        name: path
        for name, subdir in _ROOTS.items()
        if (path := db_root / subdir / db_id / f"{db_id}.sqlite").is_file()
    }
    if list(found) != [data]:
        raise SystemExit(
            f"{db_id}: found under {sorted(found)}, data column says {data}"
        )
    return found[data]


def main(train_parquet: Path, db_root: Path) -> int:
    rows = pq.read_table(train_parquet, columns=["db_id", "data", "reward_spec"])
    dropped = []
    for index, row in enumerate(rows.to_pylist()):
        gold_sql = row["reward_spec"]["ground_truth"]
        db_file = find_database(db_root, row["db_id"], row["data"])
        result = execute_sql_wrapper_single(
            str(db_file), gold_sql, _GRADING_TIMEOUT_S, ""
        )
        if reason := drop_reason(gold_sql, result[2]):
            dropped.append(DroppedQuestion(index, row["db_id"], reason))

    decision = DroppedList(
        train_sha256=hashlib.sha256(train_parquet.read_bytes()).hexdigest(),
        train_rows=rows.num_rows,
        dropped=tuple(dropped),
    )
    counts = collections.Counter(d.reason.value for d in dropped)
    provenance = {
        "about": "Rows of SkyRL-SQL-653 train.parquet left out of training: the "
        "correct SQL returns no rows (any empty answer would score 1.0, SkyRL issue "
        "#2451) or reads the current date. See docs/qwen3-small-run.md.",
        "dataset": SKYRL_QUESTIONS.label,
        "skyrl_gym": importlib.metadata.version("skyrl-gym"),
        "decided_on": date.today().isoformat(),
        "dropped_by_reason": dict(sorted(counts.items())),
        "kept": decision.expected_kept,
    }
    DROPPED_LIST.write_text(decision.to_json(provenance))
    print(f"{DROPPED_LIST.name}: {dict(counts)}, kept {decision.expected_kept}")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()))
