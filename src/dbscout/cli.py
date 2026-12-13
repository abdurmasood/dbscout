"""Command line: `dbscout eval` runs the agent on BIRD dev and saves every result."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from dbscout.data.bird import load_bird_dev
from dbscout.data.databases import build_bird_dev_root
from dbscout.eval.metrics import format_summary, summarize
from dbscout.eval.run_dir import RunDir
from dbscout.eval.runner import EpisodeRecord, EpisodeRunner, RunConfig, evaluate
from dbscout.model_client import SamplingParams

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_DATA_ROOT = Path.home() / "data" / "sql" / "db_files" / "data"
DEFAULT_RUN_DIR = Path("runs") / "qwen3-4b-bird-dev"
_BIRD_DEV = Path("bird") / "dev_20240627"
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SYSTEM_PROMPT = Path(__file__).parent / "data" / "skyrl_system_prompt.txt"


def build_parser() -> argparse.ArgumentParser:
    """Builds the dbscout argument parser."""
    parser = argparse.ArgumentParser(prog="dbscout")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("eval", help="Run the agent on BIRD dev.")
    run.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face repo id.")
    run.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    run.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    run.add_argument("--max-turns", type=int, default=5)
    run.add_argument("--limit", type=int, default=None, help="First N questions.")
    return parser


def needs_hash_seed(env: Mapping[str, str]) -> bool:
    """Whether to restart with PYTHONHASHSEED=0.

    SkyRL renders query results from a frozenset, so row order depends on the hash
    seed. A fixed seed makes reruns see the same observations.
    """
    return env.get("PYTHONHASHSEED") != "0"


def sha256_of(path: Path) -> str:
    """Returns the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv: list[str] | None = None) -> int:
    """Entry point for the dbscout command."""
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(argv)
    if needs_hash_seed(os.environ):
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        os.execve(sys.executable, [sys.executable, "-m", "dbscout.cli", *argv], env)
    return _run_eval(args)


def _run_eval(args: argparse.Namespace) -> int:
    dev_dir = args.data_root / _BIRD_DEV
    omnisql_json = args.data_root / "dev_bird.json"
    examples = load_bird_dev(dev_dir / "dev.json", omnisql_json, limit=args.limit)
    model_path = _model_snapshot(args.model)
    config = _run_config(args, model_path, [dev_dir / "dev.json", omnisql_json])
    run_dir = RunDir(args.run_dir, config)

    db_root = args.run_dir / "db_root"
    if not db_root.exists():
        build_bird_dev_root(dev_dir / "dev_databases", db_root)

    runner = _build_runner(
        model_path, RunConfig(db_root=db_root, max_turns=args.max_turns)
    )
    progress = _Progress(total=len(examples), done=len(run_dir.load_records()))
    print(
        f"run: {args.run_dir}  questions: {len(examples)}  already done: {progress.done}"
    )
    records = evaluate(examples, runner, run_dir, on_record=progress)

    summary = summarize(records)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(format_summary(summary))
    return 0


def _build_runner(model_path: Path, config: RunConfig) -> EpisodeRunner:
    # Imported here: mlx only installs on Apple Silicon, and loading takes a while.
    from transformers import AutoTokenizer

    from dbscout.mlx_model import MlxModel

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    def render(messages: list) -> str:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    return EpisodeRunner(MlxModel(str(model_path)), render, config)


def _model_snapshot(model: str) -> Path:
    # Resolve to the exact downloaded snapshot so the recorded revision is what runs.
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, local_files_only=True))


def _run_config(
    args: argparse.Namespace, model_path: Path, data_files: list[Path]
) -> dict[str, Any]:
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "model": args.model,
        "model_revision": model_path.name,
        "data_sha256": {path.name: sha256_of(path) for path in data_files},
        "system_prompt_sha256": sha256_of(_SYSTEM_PROMPT),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("skyrl-gym", "mlx-lm", "mlx", "transformers")
        },
        "sampling": vars(SamplingParams()) | {"stop": list(SamplingParams().stop)},
        "max_turns": args.max_turns,
        "limit": args.limit,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    }


def _git(*command: str) -> str:
    return subprocess.run(
        ["git", *command], cwd=_REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()


class _Progress:
    """Prints one line per finished question, with a finish-time estimate."""

    def __init__(self, total: int, done: int) -> None:
        self.total, self.done = total, done
        self._started, self._new = time.monotonic(), 0

    def __call__(self, record: EpisodeRecord) -> None:
        self.done += 1
        self._new += 1
        per_question = (time.monotonic() - self._started) / self._new
        eta = datetime.now() + timedelta(
            seconds=per_question * (self.total - self.done)
        )
        print(
            f"[{self.done}/{self.total}] {record.example_id} score={record.reward:+.0f}"
            f" answer={record.answer_correct} format={record.format_ok}"
            f" calls={record.tool_calls} {record.seconds:.0f}s"
            f" | avg {per_question:.1f}s eta {eta:%Y-%m-%d %H:%M}",
            flush=True,
        )


if __name__ == "__main__":
    sys.exit(main())
