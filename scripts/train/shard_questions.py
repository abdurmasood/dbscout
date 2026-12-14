"""Splits a training parquet's questions into shards, one per screening pod.

Keeps only the rows whose prompt fits SkyRL's prompt limit, as training sees them
(sample_questions.py's check), writes them as pool.parquet, then deals them
round-robin into shard-<k>.parquet (dbscout.eval.shards). Each shard runs on its own
pod with `dbscout eval --questions shard-<k>.parquet --samples 5`; merge_shards.py
puts the runs back together. Also writes shards.json: row counts and each shard's
extra_info.index values.

    uv run --with pyarrow python scripts/train/shard_questions.py \
        ~/data/bird_train/train_filtered.parquet runs/<screen>/shards --shards 8
"""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq
from sample_questions import MAX_PROMPT_TOKENS, prompt_fits
from transformers import AutoTokenizer

from dbscout.cli import model_snapshot
from dbscout.eval.shards import split_round_robin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path, help="a training parquet")
    parser.add_argument("output", type=Path, help="folder for the pool and shards")
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    table = pq.read_table(args.input)
    tokenizer = AutoTokenizer.from_pretrained(model_snapshot(args.model))
    fitting = [
        position
        for position, messages in enumerate(table.column("prompt").to_pylist())
        if prompt_fits(tokenizer, messages, MAX_PROMPT_TOKENS)
    ]
    pool = table.take(fitting)
    pq.write_table(pool, args.output / "pool.parquet")
    shard_indices = []
    for number, positions in enumerate(
        split_round_robin(range(pool.num_rows), args.shards)
    ):
        shard = pool.take(positions)
        pq.write_table(shard, args.output / f"shard-{number}.parquet")
        shard_indices.append(
            [info["index"] for info in shard.column("extra_info").to_pylist()]
        )
    summary = {
        "input": str(args.input),
        "rows": table.num_rows,
        "rows_within_prompt_limit": pool.num_rows,
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "shards": args.shards,
        "shard_rows": [len(indices) for indices in shard_indices],
        "shard_extra_info_index": shard_indices,
    }
    (args.output / "shards.json").write_text(json.dumps(summary) + "\n")
    print(
        f"{table.num_rows} rows, {pool.num_rows} within the prompt limit, "
        f"{args.shards} shards of {summary['shard_rows']} -> {args.output}"
    )


if __name__ == "__main__":
    main()
