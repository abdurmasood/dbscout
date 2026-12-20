"""Builds a question screen's input from SQaLe-2: one question per database, seeded.

Reads fetch_sqale2.py's files, then:

1. writes every fetched database as SQLite under <out>/data/SynSQL-2.5M/databases/
   (SkyRL's synsql layout, so `dbscout eval` and the gym find them unchanged) and
   makes them read-only;
2. drops databases that look like a BIRD dev or a held-out BIRD database: the Spider
   rule (find_leaks: same name, or Jaccard share of table or column names) or
   containment (at least half of a reference's table and column names inside it);
3. picks one question per remaining database (seeded, among those with a usable
   `verbose` phrasing), then draws N databases (seeded);
4. runs each drawn question's correct SQL as SkyRL's grader does (30 s limit) and
   counts errors, empty results, time-outs and date-dependent SQL;
5. writes each prompt with only the question's relevant_tables (SQaLe's subschema the
   question was generated from; the whole database stays queryable), because whole
   schemas have a median of 18,310 prompt tokens and only 64 of 500 fit SkyRL's
   6,000-token limit (decided 2026-12-20). Counts tokens of both forms with Qwen3-4B's
   chat template, and compares relevant_tables with the tables the correct SQL reads.

Writes, refusing to overwrite: <out>/screen/sqale2_sample<N>.parquet (the questions
whose correct SQL runs and does not read today's date, in the training parquets'
columns, data "synsql"; questions whose correct SQL returns no rows are kept and
flagged in sample.jsonl), <out>/screen/sample.jsonl (every drawn question with its
checks) and <out>/screen/report.json.

    uv run --with pyarrow python scripts/train/build_sqale2_screen.py ~/data/sqale2 \
        ~/data/sql/db_files/data/bird/dev_20240627 \
        ~/data/bird_train/bird/train/train_tables.json \
        ~/data/bird_train/heldout_dbs.parquet --questions 500 --seed 20261220
"""

import argparse
import hashlib
import json
import random
import re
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
from dbscout.data.prompt import build_skyrl_prompt
from dbscout.data.spider_train import SchemaNames, find_leaks, schema_names
from dbscout.data.sqale import (
    build_database,
    column_names,
    find_contained,
    omnisql_schema,
    rows_per_table,
    table_names,
)
from dbscout.data.train_filter import is_date_dependent

MAX_PROMPT_TOKENS = 6000  # trainer.max_prompt_length in qwen3_4b_small.sh
_GRADING_TIMEOUT_S = 30  # skyrl_gym's calculate_reward_single default
_WORKERS = 8
_DATA = "synsql"
# The SQaLe library's placeholder test for a phrasing ("...", "<string>", "**hard**").
_PLACEHOLDER = re.compile(
    r"[\s.…]*|<[^>]*>|\**\s*(simple|moderate|hard)\s*\**", re.IGNORECASE
)


def db_file(root: Path, schema_id: str) -> Path:
    return root / "SynSQL-2.5M" / "databases" / schema_id / f"{schema_id}.sqlite"


def build_all(schemas: pa.Table, root: Path) -> None:
    for row in schemas.to_pylist():
        path = db_file(root, row["schema_id"])
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        build_database(row["full_schema"], row["schema_content"], path)
        path.chmod(0o444)


def names_of(path: Path) -> SchemaNames:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        tables = table_names(connection)
        columns = [c for t in tables for c in column_names(connection, t)]
    return schema_names(
        {
            "table_names_original": tables,
            "column_names_original": [(0, c) for c in columns],
        }
    )


def references(bird_dev: Path, bird_train_tables: Path, heldout: Path) -> dict:
    held = set(pq.read_table(heldout, columns=["db_id"]).column(0).to_pylist())
    dev = json.loads((bird_dev / "dev_tables.json").read_text())
    train = [e for e in json.loads(bird_train_tables.read_text()) if e["db_id"] in held]
    found = {e["db_id"]: schema_names(e) for e in dev + train}
    if len(dev) != 11 or len(train) != 10 or len(found) != 21:
        raise SystemExit(
            f"expected 11 BIRD dev + 10 held-out databases: {sorted(found)}"
        )
    return found


def excluded(root: Path, schema_ids: list[str], refs: dict) -> dict[str, dict]:
    """Databases like a reference, with the rule and the reference they match."""
    candidates = {s: names_of(db_file(root, s)) for s in schema_ids}
    found = {
        s: {
            "rule": "jaccard",
            "like": leak.reference,
            "table_share": round(leak.table_share, 3),
            "column_share": round(leak.column_share, 3),
        }
        for s, leak in find_leaks(candidates, refs).items()
    }
    as_sets = {r: (n.tables, n.columns) for r, n in refs.items()}
    for s, names in candidates.items():
        hit = find_contained(names.tables, names.columns, as_sets)
        if hit and s not in found:
            found[s] = {
                "rule": "contained",
                "like": hit.reference,
                "table_share": round(hit.tables, 3),
                "column_share": round(hit.columns, 3),
            }
    return found


def usable(text: Any) -> bool:
    return isinstance(text, str) and not _PLACEHOLDER.fullmatch(text.strip())


def pick_questions(queries: pa.Table, schema_ids: list[str], seed: int) -> list[dict]:
    wanted = set(schema_ids)
    by_schema: dict[str, list[dict]] = {}
    for row in queries.to_pylist():
        if row["schema_id"] in wanted and usable(row["questions.verbose"]):
            by_schema.setdefault(row["schema_id"], []).append(row)
    rng = random.Random(seed)
    return [
        rng.choice(sorted(by_schema[s], key=lambda r: r["question_id"]))
        for s in sorted(by_schema)
    ]


def run_gold(args: tuple[str, str]) -> dict[str, Any]:
    path, sql = args
    started = time.monotonic()
    rows = execute_sql_wrapper_single(path, sql, _GRADING_TIMEOUT_S, "")[2]
    seconds = time.monotonic() - started
    return {
        "gold_error": rows is None and seconds < _GRADING_TIMEOUT_S,
        "gold_timeout": rows is None and seconds >= _GRADING_TIMEOUT_S,
        "gold_rows": None if rows is None else len(rows),
        "gold_matches_stored": None,
        "_rows": rows,
    }


def matches_stored(rows: frozenset | None, stored: str) -> bool | None:
    """Whether SQaLe's stored first rows are all in the result (floats to 4 places)."""
    if rows is None:
        return None

    def norm(row):
        return tuple(round(v, 4) if isinstance(v, float) else v for v in row)

    ours = {norm(r) for r in rows}
    return all(norm(r) in ours for r in json.loads(stored or "[]"))


def gold_tables(path: Path, sql: str) -> set[str] | None:
    """Tables the SQL reads, lowercased, from SQLite's authorizer while preparing it."""
    read: set[str] = set()

    def authorize(action, table, *_):
        if action == sqlite3.SQLITE_READ and table:
            read.add(table.lower())
        return sqlite3.SQLITE_OK

    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        connection.set_authorizer(authorize)
        try:
            connection.execute(f"EXPLAIN {sql}")
        except sqlite3.Error:
            return None
    return read


def schema_text(path: Path, tables: list[str] | None) -> str:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as connection:
        return omnisql_schema(connection, tables)


def prompt_tokens(tokenizer, messages) -> int:
    text = tokenizer.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def training_row(index: int, question: dict, schema: str) -> dict[str, Any]:
    text, sql = question["questions.verbose"], question["sql"]
    system, user = build_skyrl_prompt(schema, "", text)
    return {
        "input_seq": "",
        "output_seq": "",
        "db_id": question["schema_id"],
        "sql": sql,
        "question": text,
        "schema": schema,
        "data": _DATA,
        "external_knowledge": "",
        "data_source": _DATA,
        "prompt": [system, user],
        "env_class": "text2sql",
        "reward_spec": {"ground_truth": sql, "method": "rule"},
        "extra_info": {"index": index, "split": "train"},
    }


def table_size_stats(root: Path, schema_ids: list[str]) -> dict[str, Any]:
    every = []
    for s in schema_ids:
        with sqlite3.connect(f"file:{db_file(root, s)}?mode=ro", uri=True) as c:
            every += rows_per_table(c).values()
    return {
        "tables": len(every),
        "median_rows": statistics.median(every),
        "empty_tables": sum(n == 0 for n in every),
        "median_tables_per_db": statistics.median(
            [
                len(
                    table_names(
                        sqlite3.connect(f"file:{db_file(root, s)}?mode=ro", uri=True)
                    )
                )
                for s in schema_ids
            ]
        ),
    }


def summarize(values: list[int]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "median": statistics.median(ordered),
        "p90": ordered[int(0.9 * len(ordered))],
        "max": ordered[-1],
        f"<= {MAX_PROMPT_TOKENS}": sum(v <= MAX_PROMPT_TOKENS for v in ordered),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sqale", type=Path, help="fetch_sqale2.py's output folder")
    parser.add_argument("bird_dev", type=Path, help="holds dev_tables.json")
    parser.add_argument("bird_train_tables", type=Path, help="BIRD train_tables.json")
    parser.add_argument("heldout", type=Path, help="heldout_dbs.parquet")
    parser.add_argument("--questions", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261220)
    args = parser.parse_args()
    root, out = args.sqale / "data", args.sqale / "screen"
    if out.exists():
        raise SystemExit(f"refusing to overwrite {out}")

    schemas = pq.read_table(args.sqale / "schemas_sample.parquet")
    build_all(schemas, root)
    schema_ids = sorted(schemas.column("schema_id").to_pylist())
    dropped = excluded(
        root,
        schema_ids,
        references(args.bird_dev, args.bird_train_tables, args.heldout),
    )
    kept_ids = [s for s in schema_ids if s not in dropped]
    queries = pq.read_table(args.sqale / "queries_train.parquet")
    candidates = pick_questions(queries, kept_ids, args.seed)
    drawn = sorted(
        random.Random(args.seed).sample(candidates, args.questions),
        key=lambda q: q["question_id"],
    )

    with ProcessPoolExecutor(_WORKERS) as pool:
        runs = list(
            pool.map(
                run_gold,
                [(str(db_file(root, q["schema_id"])), q["sql"]) for q in drawn],
            )
        )
    tokenizer = AutoTokenizer.from_pretrained(model_snapshot("Qwen/Qwen3-4B"))
    records, rows = [], []
    for index, (question, run) in enumerate(zip(drawn, runs)):
        path = db_file(root, question["schema_id"])
        full = schema_text(path, None)
        relevant = schema_text(path, json.loads(question["relevant_tables"]))
        record = {k: v for k, v in run.items() if k != "_rows"} | {
            "index": index,
            "question_id": question["question_id"],
            "schema_id": question["schema_id"],
            "difficulty": question["difficulty"],
            "date_dependent": is_date_dependent(question["sql"]),
            "gold_matches_stored": matches_stored(
                run["_rows"], question["execution_result"]
            ),
            "tokens_full": prompt_tokens(
                tokenizer, build_skyrl_prompt(full, "", question["questions.verbose"])
            ),
            "tokens_relevant": prompt_tokens(
                tokenizer,
                build_skyrl_prompt(relevant, "", question["questions.verbose"]),
            ),
        }
        listed = {t.lower() for t in json.loads(question["relevant_tables"])}
        used = gold_tables(path, question["sql"])
        record |= {
            "relevant_tables": len(listed),
            "gold_tables": None if used is None else len(used),
            "relevant_is_gold": used is not None and listed == used,
            "gold_within_relevant": used is not None and used <= listed,
            "gold_no_rows_flag": run["gold_rows"] == 0,
        }
        record["screened"] = (
            run["gold_rows"] is not None and not record["date_dependent"]
        )
        records.append(record)
        if record["screened"]:
            rows.append(training_row(index, question, relevant))

    out.mkdir(parents=True)
    output = out / f"sqale2_sample{args.questions}.parquet"
    pq.write_table(pa.Table.from_pylist(rows), output)
    (out / "sample.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    report = {
        "seed": args.seed,
        "databases_fetched": len(schema_ids),
        "databases_excluded": len(dropped),
        "excluded": dropped,
        "databases_with_usable_question": len(candidates),
        "drawn": len(drawn),
        "drawn_databases": len({q["schema_id"] for q in drawn}),
        "gold_error": sum(r["gold_error"] for r in records),
        "gold_timeout": sum(r["gold_timeout"] for r in records),
        "gold_no_rows": sum(r["gold_rows"] == 0 for r in records),
        "date_dependent": sum(r["date_dependent"] for r in records),
        "gold_matches_stored": sum(bool(r["gold_matches_stored"]) for r in records),
        "screened": len(rows),
        "screened_gold_no_rows": [
            r["index"] for r in records if r["screened"] and r["gold_no_rows_flag"]
        ],
        "relevant_vs_gold": {
            "median_relevant_tables": statistics.median(
                r["relevant_tables"] for r in records
            ),
            "median_gold_tables": statistics.median(
                r["gold_tables"] for r in records if r["gold_tables"] is not None
            ),
            "relevant_is_gold": sum(r["relevant_is_gold"] for r in records),
            "gold_within_relevant": sum(r["gold_within_relevant"] for r in records),
            "gold_tables_unparsed": sum(r["gold_tables"] is None for r in records),
        },
        "difficulty": {
            d: sum(r["difficulty"] == d for r in records)
            for d in ("simple", "moderate", "hard")
        },
        "tables_drawn": table_size_stats(root, sorted({q["schema_id"] for q in drawn})),
        "tokens_full": summarize([r["tokens_full"] for r in records]),
        "tokens_relevant": summarize([r["tokens_relevant"] for r in records]),
        "output": str(output),
        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "excluded"}, indent=1))


if __name__ == "__main__":
    main()
