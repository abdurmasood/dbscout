"""Writes train_filtered.parquet: train.parquet minus the committed dropped rows.

The dropped rows (src/dbscout/data/skyrl_sql_653_dropped.json) are questions whose
correct SQL returns no rows or reads the current date; see train_filter.py. Fails
if train.parquet is not the file that list was decided on, or if the written file
does not hold exactly the rows the list implies.

Needs only pyarrow, so it runs in SkyRL's venv on the pod:
    $SKYRL_VENV/bin/python scripts/train/filter_train_data.py \
        $DBSCOUT_DATA/train.parquet $DBSCOUT_DATA/train_filtered.parquet
"""

import hashlib
import sys
from pathlib import Path

import pyarrow.parquet as pq

# Imported by path: SkyRL's venv does not have dbscout installed. train_filter is
# pure Python with no third-party imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from dbscout.data.train_filter import (
    DROPPED_LIST,
    DroppedList,
    DroppedListError,
    kept_indices,
)


def main(train_parquet: Path, output: Path) -> int:
    dropped = DroppedList.from_json(DROPPED_LIST.read_text())
    table = pq.read_table(train_parquet)
    sha256 = hashlib.sha256(train_parquet.read_bytes()).hexdigest()
    kept = kept_indices(dropped, sha256, table.column("db_id").to_pylist())

    partial = output.with_name(output.name + ".partial")
    pq.write_table(table.take(kept), partial)
    written = pq.read_metadata(partial).num_rows
    if written != dropped.expected_kept:
        partial.unlink()
        raise DroppedListError(
            f"wrote {written} rows, expected {dropped.expected_kept}"
        )
    partial.replace(output)
    print(
        f"{output}: kept {written} of {dropped.train_rows} rows, "
        f"dropped {len(dropped.dropped)} listed in {DROPPED_LIST.name}"
    )
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__.strip().splitlines()[-2].strip())
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
