"""Downloads the part of SQaLe-2 (trl-lab, MIT) that a question screen needs.

SQaLe-2 is two Hugging Face datasets that join on schema_id:
trl-lab/SQaLe-2-text-to-SQL-Queries (177,377 questions, one 278 MB train parquet) and
trl-lab/SQaLe-2-text-to-SQL-Schemas (9,259 databases as DDL plus JSON rows, 3.85 GB of
train parquet in 160 row groups of about 57 databases each). Only the train split is
used: test stays clean for evaluation.

The databases are taken whole row group by whole row group, so the download is only
the row groups drawn. A row group holds about 57 schema_ids spread over the whole id
range, so a few row groups are a spread sample of databases. Writes, refusing to
overwrite:

    <out>/queries_train.parquet   the train questions, without the 7 rephrasings
    <out>/schemas_sample.parquet  every database of the drawn row groups
    <out>/fetch.json              the row groups drawn, the seed, the revisions

    uv run --with pyarrow python scripts/train/fetch_sqale2.py ~/data/sqale2 \
        --row-groups 10 --seed 20261220
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem

QUERIES_REPO = "trl-lab/SQaLe-2-text-to-SQL-Queries"
SCHEMAS_REPO = "trl-lab/SQaLe-2-text-to-SQL-Schemas"
SCHEMA_SHARDS = 16
QUERY_COLUMNS = [
    "question_id",
    "schema_id",
    "sql",
    "difficulty",
    "questions.verbose",
    "relevant_tables",
    "number_of_relevant_tables",
    "execution_result",
]
_BLOCK = 1 << 20


def revision(repo: str) -> str:
    return HfApi().dataset_info(repo).sha


def schema_shard(repo_revision: str, shard: int) -> str:
    return (
        f"datasets/{SCHEMAS_REPO}@{repo_revision}/data/"
        f"train-{shard:05d}-of-{SCHEMA_SHARDS:05d}.parquet"
    )


def list_row_groups(fs: HfFileSystem, repo_revision: str) -> list[tuple[int, int]]:
    """Every (shard, row group) of the Schemas train split, from parquet footers."""
    groups = []
    for shard in range(SCHEMA_SHARDS):
        with fs.open(schema_shard(repo_revision, shard), "rb", block_size=_BLOCK) as f:
            count = pq.ParquetFile(f).metadata.num_row_groups
        groups += [(shard, group) for group in range(count)]
    return groups


def read_row_groups(
    fs: HfFileSystem, repo_revision: str, drawn: list[tuple[int, int]]
) -> pa.Table:
    tables = []
    for shard, group in drawn:
        with fs.open(schema_shard(repo_revision, shard), "rb", block_size=_BLOCK) as f:
            tables.append(pq.ParquetFile(f).read_row_group(group))
    return pa.concat_tables(tables)


def read_queries(fs: HfFileSystem, repo_revision: str) -> pa.Table:
    path = f"datasets/{QUERIES_REPO}@{repo_revision}/data/train-00000-of-00001.parquet"
    with fs.open(path, "rb", block_size=_BLOCK) as f:
        table = pq.ParquetFile(f).read(columns=QUERY_COLUMNS)
    return table.flatten() if "questions" in table.column_names else table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--row-groups", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    outputs = [
        args.out / n for n in ("queries_train.parquet", "schemas_sample.parquet")
    ]
    if any(path.exists() for path in outputs):
        raise SystemExit(f"refusing to overwrite files in {args.out}")
    args.out.mkdir(parents=True, exist_ok=True)

    fs = HfFileSystem()
    revisions = {repo: revision(repo) for repo in (QUERIES_REPO, SCHEMAS_REPO)}
    groups = list_row_groups(fs, revisions[SCHEMAS_REPO])
    drawn = sorted(random.Random(args.seed).sample(groups, args.row_groups))
    schemas = read_row_groups(fs, revisions[SCHEMAS_REPO], drawn)
    queries = read_queries(fs, revisions[QUERIES_REPO])
    pq.write_table(queries, outputs[0])
    pq.write_table(schemas, outputs[1])
    report = {
        "revisions": revisions,
        "seed": args.seed,
        "row_groups_total": len(groups),
        "row_groups_drawn": drawn,
        "schemas": schemas.num_rows,
        "questions": queries.num_rows,
    }
    (args.out / "fetch.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "row_groups_drawn"}))


if __name__ == "__main__":
    main()
