"""Takes a seeded sample of a training parquet's questions, as training would see them.

Keeps only the rows whose prompt fits SkyRL's prompt limit (trainer.max_prompt_length,
6,000 tokens in qwen3_4b_small.sh; SkyRL drops longer prompts before training), then
draws N rows with a fixed seed. Writes the sample as a parquet with the input's
columns, for `dbscout eval --questions`, and its extra_info.index values as JSON.

    uv run --with pyarrow python scripts/train/sample_questions.py \
        ~/data/bird_train/train_filtered.parquet sample200.parquet sample200_ids.json
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from dbscout.cli import model_snapshot

MAX_PROMPT_TOKENS = 6000  # trainer.max_prompt_length in qwen3_4b_small.sh
DEFAULT_SEED = 20261214


def prompt_fits(tokenizer, messages: list[dict[str, str]], limit: int) -> bool:
    """Whether the rendered prompt, opened for the model's turn, is within limit."""
    # Rendered as text, then encoded: with tokenize=True, transformers 5 returns a
    # dict, whose len() is its number of keys.
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    return len(tokenizer(text, add_special_tokens=False)["input_ids"]) <= limit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("input", type=Path, help="a training parquet")
    parser.add_argument("output", type=Path, help="where to write the sample")
    parser.add_argument("ids", type=Path, help="where to write the sample's indices")
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    args = parser.parse_args()

    table = pq.read_table(args.input)
    tokenizer = AutoTokenizer.from_pretrained(model_snapshot(args.model))
    prompts = table.column("prompt").to_pylist()
    fitting = [
        position
        for position, messages in enumerate(prompts)
        if prompt_fits(tokenizer, messages, MAX_PROMPT_TOKENS)
    ]
    chosen = sorted(random.Random(args.seed).sample(fitting, args.count))
    sample = table.take(chosen)
    pq.write_table(sample, args.output)
    indices = [info["index"] for info in sample.column("extra_info").to_pylist()]
    args.ids.write_text(
        json.dumps(
            {
                "input": str(args.input),
                "rows": table.num_rows,
                "rows_within_prompt_limit": len(fitting),
                "max_prompt_tokens": MAX_PROMPT_TOKENS,
                "seed": args.seed,
                "count": args.count,
                "extra_info_index": indices,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"{table.num_rows} rows, {len(fitting)} within the prompt limit, "
        f"{len(chosen)} sampled -> {args.output}"
    )


if __name__ == "__main__":
    main()
