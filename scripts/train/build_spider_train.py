"""Builds Spider train in the BIRD training parquets' format, for option B (run 8 plan).

Pairs Spider's train_spider.json with OmniSQL's train_spider.json
(dbscout.data.spider_train), then drops, in this order, counting what is left:

1. databases that look like a BIRD dev or a held-out BIRD database (find_leaks), and
   any question whose text is also a BIRD dev question;
1b. databases whose tables are all empty;
2. questions whose correct SQL reads today's date;
3. questions whose correct SQL fails or times out (skyrl-gym 0.4.0's executor);
4. questions whose correct SQL returns no rows (any empty answer would score 1.0);
5. questions whose prompt is over SkyRL's 6,000-token limit (Qwen3-4B's template).

Checks that every row's system prompt is the reference parquet's, and that rows also
in SkyRL-SQL-653 have exactly its prompt. Writes the kept rows with the reference
parquet's columns, in train_spider.json order, and prints a JSON report: counts,
dropped databases and why, and rows per table of every database. Refuses to
overwrite the output. train_others.json is not used: OmniSQL has no prompts for it
and its 6 databases are empty in data.zip.

    uv run --with pyarrow python scripts/train/build_spider_train.py \
        ~/data/spider/data ~/data/sql/db_files/data/bird/dev_20240627 \
        ~/data/bird_train/bird/train/train_tables.json \
        ~/data/bird_train/heldout_dbs.parquet \
        ~/data/bird_train/train_minus_heldout_dbs.parquet \
        ~/data/sql/train.parquet ~/data/spider/train_spider.parquet
"""

import argparse
import collections
import hashlib
import json
import sqlite3
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from skyrl_gym.envs.sql.utils import execute_sql_wrapper_single
from transformers import AutoTokenizer

import dbscout.env.episode  # noqa: F401  makes skyrl-gym's connections read-only
from dbscout.cli import model_snapshot
from dbscout.data.bird_train import GoldRun, bird_drop_reason, find_dev_overlap
from dbscout.data.spider_train import (
    build_spider_train_rows,
    find_leaks,
    schema_names,
)

MAX_PROMPT_TOKENS = 6000  # trainer.max_prompt_length in qwen3_4b_small.sh
_GRADING_TIMEOUT_S = 30  # skyrl_gym's calculate_reward_single default
_WORKERS = 8


def run_gold(db_file: str, sql: str) -> GoldRun:
    """Runs one correct SQL as SkyRL's grader does, noting whether it timed out."""
    started = time.monotonic()
    rows = execute_sql_wrapper_single(db_file, sql, _GRADING_TIMEOUT_S, "")[2]
    timed_out = rows is None and time.monotonic() - started >= _GRADING_TIMEOUT_S
    return GoldRun(rows, timed_out)


def db_file(databases: Path, db_id: str) -> str:
    return str(databases / db_id / f"{db_id}.sqlite")


def rows_per_table(path: str) -> dict[str, int]:
    """Row count of every table of a database, read-only."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        tables = [
            name
            for (name,) in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%'"
            )
        ]
        return {
            t: connection.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0]
            for t in tables
        }


def table_sizes(databases: Path, db_ids: set[str]) -> dict[str, Any]:
    per_db = {db: rows_per_table(db_file(databases, db)) for db in sorted(db_ids)}
    every = [count for counts in per_db.values() for count in counts.values()]
    return {
        "overall_median": statistics.median(every),
        "tables": len(every),
        "empty_tables": sum(count == 0 for count in every),
        "per_database": {
            db: {
                "tables": len(counts),
                "median": statistics.median(counts.values()),
                "empty_share": sum(c == 0 for c in counts.values()) / len(counts),
            }
            for db, counts in per_db.items()
        },
    }


def leaky_databases(
    rows: list[dict[str, Any]], spider: Path, bird_dev: Path, args: argparse.Namespace
) -> dict[str, dict[str, Any]]:
    """Spider databases that look like a BIRD dev or held-out BIRD database."""
    spider_tables = json.loads((spider / "tables.json").read_text())
    used = {row["db_id"] for row in rows}
    candidates = {
        e["db_id"]: schema_names(e) for e in spider_tables if e["db_id"] in used
    }
    heldout = set(pq.read_table(args.heldout, columns=["db_id"]).column(0).to_pylist())
    bird_train_tables = json.loads(args.bird_train_tables.read_text())
    references = {
        f"BIRD dev {e['db_id']}": schema_names(e)
        for e in json.loads((bird_dev / "dev_tables.json").read_text())
    } | {
        f"held-out {e['db_id']}": schema_names(e)
        for e in bird_train_tables
        if e["db_id"] in heldout
    }
    if len(references) != 21:
        raise SystemExit(f"expected 11 BIRD dev + 10 held-out databases: {references}")
    # Names are compared without the "BIRD dev " / "held-out " label.
    by_name = {key.split(" ")[-1]: value for key, value in references.items()}
    labels = {key.split(" ")[-1]: key for key in references}
    return {
        db: {
            "like": labels[leak.reference],
            "same_name": leak.same_name,
            "table_share": round(leak.table_share, 3),
            "column_share": round(leak.column_share, 3),
        }
        for db, leak in sorted(find_leaks(candidates, by_name).items())
    }


def check_prompts(
    rows: list[dict[str, Any]], reference: Path, skyrl_653: Path
) -> dict[str, int]:
    """Same system prompt as the reference; same prompt as SkyRL-SQL-653's rows."""
    system = pq.read_table(reference, columns=["prompt"]).column(0)[0].as_py()[0]
    if any(row["prompt"][0] != system for row in rows):
        raise SystemExit("a row's system prompt differs from the reference parquet's")
    # A few Spider questions repeat within a database, so a key can have 2 prompts.
    ours: dict[tuple[str, str], list] = {}
    for row in rows:
        ours.setdefault((row["db_id"], row["question"]), []).append(row["prompt"])
    theirs = [
        r
        for r in pq.read_table(skyrl_653).to_pylist()
        if r["data"] == "spider" and (r["db_id"], r["question"]) in ours
    ]
    differing = [
        r for r in theirs if r["prompt"] not in ours[(r["db_id"], r["question"])]
    ]
    if differing:
        raise SystemExit(f"{len(differing)} prompts differ from SkyRL-SQL-653's")
    return {"skyrl_653_rows_compared": len(theirs), "differing": 0}


def prompt_tokens(rows: list[dict[str, Any]]) -> list[int]:
    """Prompt length as SkyRL counts it: the template opened for the model's turn."""
    tokenizer = AutoTokenizer.from_pretrained(model_snapshot("Qwen/Qwen3-4B"))
    texts = [
        tokenizer.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True
        )
        for row in rows
    ]
    return [len(ids) for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]


def main(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    spider = args.data / "spider"
    databases = spider / "database"
    rows = build_spider_train_rows(
        json.loads((spider / "train_spider.json").read_text()),
        json.loads((args.data / "train_spider.json").read_text()),
    )
    report: dict[str, Any] = {
        "prompts": check_prompts(rows, args.reference, args.skyrl_653)
    }
    counts = {"train_spider.json": len(rows)}
    # Every train_spider.json database, before any is dropped.
    report["rows_per_table"] = table_sizes(databases, {r["db_id"] for r in rows})

    leaks = leaky_databases(rows, spider, args.bird_dev, args)
    overlap = find_dev_overlap(
        rows, json.loads((args.bird_dev / "dev.json").read_text())
    )
    rows = [
        r
        for r in rows
        if r["db_id"] not in leaks and r["question"] not in overlap.questions
    ]
    counts["after dropping leaky databases"] = len(rows)
    report["dropped_databases"] = leaks

    # With no rows anywhere, a COUNT(*) gold still returns a row (0), so the
    # empty-result filter below would keep its questions.
    empty = sorted(
        db
        for db, sizes in report["rows_per_table"]["per_database"].items()
        if sizes["empty_share"] == 1.0
    )
    rows = [r for r in rows if r["db_id"] not in empty]
    counts["after dropping databases with no rows"] = len(rows)
    report["dropped_empty_databases"] = empty
    report["bird_dev_questions_in_spider"] = sorted(overlap.questions)

    with ProcessPoolExecutor(_WORKERS) as pool:
        runs = list(
            pool.map(
                run_gold,
                [db_file(databases, r["db_id"]) for r in rows],
                [r["sql"] for r in rows],
                chunksize=16,
            )
        )
    reasons = [bird_drop_reason(r["sql"], run) for r, run in zip(rows, runs)]
    report["dropped_questions_by_reason"] = dict(
        collections.Counter(str(reason) for reason in reasons if reason)
    )
    for label, reason_values in (
        ("after dropping date-dependent gold", {"date_dependent"}),
        ("after dropping gold that fails or times out", {"gold_error", "gold_timeout"}),
        ("after dropping gold with no rows", {"empty_result"}),
    ):
        keep = [str(reason) not in reason_values for reason in reasons]
        rows = [r for r, k in zip(rows, keep) if k]
        reasons = [reason for reason, k in zip(reasons, keep) if k]
        counts[label] = len(rows)

    tokens = prompt_tokens(rows)
    rows = [r for r, n in zip(rows, tokens) if n <= MAX_PROMPT_TOKENS]
    counts[f"after dropping prompts over {MAX_PROMPT_TOKENS} tokens"] = len(rows)
    report["prompt_tokens_max"] = max(tokens)

    schema = pq.read_schema(args.reference)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), args.output)
    report["counts"] = counts
    report["databases"] = len({r["db_id"] for r in rows})
    report["output"] = str(args.output)
    report["sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("data", type=Path, help="holds train_spider.json and spider/")
    parser.add_argument("bird_dev", type=Path, help="holds dev.json, dev_tables.json")
    parser.add_argument("bird_train_tables", type=Path, help="BIRD train_tables.json")
    parser.add_argument("heldout", type=Path, help="heldout_dbs.parquet")
    parser.add_argument("reference", type=Path, help="train_minus_heldout_dbs.parquet")
    parser.add_argument("skyrl_653", type=Path, help="SkyRL-SQL-653's train.parquet")
    parser.add_argument("output", type=Path, help="train_spider.parquet")
    main(parser.parse_args())
