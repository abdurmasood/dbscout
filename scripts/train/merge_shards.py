"""Merges the shard runs of one screen into a single run folder.

Each shard run folder (manifest.json, episodes.jsonl) came from
`dbscout eval --questions shard-<k>.parquet --samples N`. Checks that the shards ran
with the same settings, apart from their questions file, and that together they hold
every episode of the pool exactly once (dbscout.eval.shards). Writes OUTPUT/
episodes.jsonl (shard by shard) and OUTPUT/merge.json, for score_groups.py.

    uv run --with pyarrow python scripts/train/merge_shards.py \
        runs/<screen>/shards/pool.parquet runs/<screen>/merged \
        runs/<screen>/pods/shard-*/run --samples 5
"""

import argparse
import json
from pathlib import Path

from dbscout.data.questions import load_questions, repeat_samples
from dbscout.eval.shards import check_same_settings, merge_records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("pool", type=Path, help="the pool parquet the shards split")
    parser.add_argument("output", type=Path, help="folder for the merged run")
    parser.add_argument("runs", type=Path, nargs="+", help="the shard run folders")
    parser.add_argument("--samples", type=int, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    configs = [
        json.loads((run / "manifest.json").read_text())["config"] for run in args.runs
    ]
    check_same_settings(configs)
    if configs[0]["samples"] != args.samples:
        raise SystemExit(
            f"the shards ran {configs[0]['samples']} samples, not {args.samples}"
        )
    expected = {e.id for e in repeat_samples(load_questions(args.pool), args.samples)}
    shards = [
        [json.loads(line) for line in (run / "episodes.jsonl").open(encoding="utf-8")]
        for run in args.runs
    ]
    records = merge_records(shards, expected)

    with (args.output / "episodes.jsonl").open("w", encoding="utf-8") as out:
        out.writelines(json.dumps(record) + "\n" for record in records)
    summary = {
        "pool": str(args.pool),
        "samples": args.samples,
        "episodes": len(records),
        "shards": [
            {"run": str(run), "episodes": len(shard), "config": config}
            for run, shard, config in zip(args.runs, shards, configs)
        ],
    }
    (args.output / "merge.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{len(args.runs)} shards, {len(records)} episodes -> {args.output}")


if __name__ == "__main__":
    main()
