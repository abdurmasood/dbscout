"""Command line: `dbscout eval` runs the agent on BIRD dev, or on a training parquet's
questions, and saves every result."""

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
from enum import StrEnum
from pathlib import Path
from typing import Any

from dbscout.data.bird import load_bird_dev
from dbscout.data.databases import build_bird_dev_root
from dbscout.data.example import Example
from dbscout.data.prompt import PromptVariant, system_prompt_sha256
from dbscout.data.questions import load_questions, repeat_samples
from dbscout.eval.metrics import format_summary, summarize
from dbscout.eval.pick import FROZEN_BACKUP
from dbscout.eval.run_dir import RunDir
from dbscout.eval.runner import (
    EpisodeRecord,
    EpisodeRunner,
    QuestionRunner,
    RunConfig,
    VotingRunner,
    evaluate,
)
from dbscout.eval.turns import TurnFormatter, TurnLayout
from dbscout.model_client import CompletionModel, ModelClient, SamplingParams
from dbscout.setup.pins import QWEN3_4B

DEFAULT_MODEL = "Qwen/Qwen3-4B"
DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
DEFAULT_DATA_ROOT = Path.home() / "data" / "sql" / "db_files" / "data"
DEFAULT_RUN_DIR = Path("runs") / "qwen3-4b-bird-dev"
_BIRD_DEV = Path("bird") / "dev_20240627"
_REPO_ROOT = Path(__file__).resolve().parents[2]


class Engine(StrEnum):
    """What runs the model."""

    MLX = "mlx"  # In this process, on Apple Silicon.
    VLLM = "vllm"  # A vLLM server's OpenAI-style API, on a GPU machine.


# Packages in this process whose versions the manifest records, per engine.
_CLIENT_PACKAGES = {
    Engine.MLX: ("skyrl-gym", "mlx-lm", "mlx", "transformers"),
    Engine.VLLM: ("skyrl-gym", "transformers"),
}


class ServedModelError(RuntimeError):
    """The model server is not serving the model snapshot this run records."""


def build_parser() -> argparse.ArgumentParser:
    """Builds the dbscout argument parser."""
    parser = argparse.ArgumentParser(prog="dbscout")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser(
        "eval", help="Run the agent on BIRD dev or on a training parquet's questions."
    )
    run.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Hugging Face repo id, or a local model folder (e.g. a training export).",
    )
    run.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="OmniSQL's data folder; with --questions, the database root in SkyRL's "
        "layout (e.g. <root>/bird/train/train_databases).",
    )
    run.add_argument(
        "--questions",
        type=Path,
        default=None,
        help="A training parquet (SkyRL's row format) to run instead of BIRD dev, "
        "with each row's own prompt. Needs `uv run --with pyarrow`.",
    )
    run.add_argument(
        "--samples",
        type=int,
        default=1,
        help="Episodes per question; above 1 they are recorded as <id>#<k>.",
    )
    run.add_argument(
        "--attempts",
        type=int,
        default=1,
        help="Answer each question this many times and keep the answer the frozen "
        "backup vote picks by the rows each final SQL returns (docs/picking-frozen.md"
        "); 5 is the voted setting. 1 answers once.",
    )
    run.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    run.add_argument("--max-turns", type=int, default=5)
    run.add_argument("--limit", type=int, default=None, help="First N questions.")
    run.add_argument("--engine", type=Engine, choices=list(Engine), default=Engine.MLX)
    run.add_argument(
        "--server-url", default=DEFAULT_SERVER_URL, help="vLLM server (--engine vllm)."
    )
    run.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Questions in flight at once; above 1 needs --engine vllm.",
    )
    run.add_argument(
        "--turn-layout",
        type=TurnLayout,
        choices=list(TurnLayout),
        default=TurnLayout.CONVERSATION,
        help="Where SQL results go: each in its own user message (SkyRL's "
        "use_conversation_multi_turn=true), or all in one assistant message, as the "
        "first baselines ran.",
    )
    run.add_argument(
        "--temperature",
        type=float,
        default=SamplingParams().temperature,
        help="Sampling temperature; 0 is greedy decoding.",
    )
    run.add_argument(
        "--prompt-variant",
        type=PromptVariant,
        choices=list(PromptVariant),
        default=PromptVariant.SKYRL,
        help="BIRD dev's system prompt: SkyRL's, as training uses, or with one line "
        "asking the model to run its final SQL before answering.",
    )
    return parser


def check_args(args: argparse.Namespace) -> None:
    """Rejects option combinations that cannot run.

    Raises:
        ValueError: If concurrency is below 1, or above 1 without vLLM (MLX runs
            one generation at a time on the thread that loaded the model), if
            samples or attempts is below 1, if temperature is negative, or if a prompt variant
            is asked for with --questions, whose rows carry their own prompts.
    """
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")
    if args.attempts < 1:
        raise ValueError("--attempts must be at least 1")
    if args.concurrency < 1:
        raise ValueError("--concurrency must be at least 1")
    if args.concurrency > 1 and args.engine is not Engine.VLLM:
        raise ValueError("--concurrency above 1 needs --engine vllm")
    if args.temperature < 0:
        raise ValueError("--temperature must not be negative")
    if args.questions is not None and args.prompt_variant is not PromptVariant.SKYRL:
        raise ValueError("--prompt-variant only applies to BIRD dev, not --questions")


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
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        check_args(args)
    except ValueError as error:
        parser.error(str(error))
    if needs_hash_seed(os.environ):
        env = {**os.environ, "PYTHONHASHSEED": "0"}
        os.execve(sys.executable, [sys.executable, "-m", "dbscout.cli", *argv], env)
    return _run_eval(args)


def _run_eval(args: argparse.Namespace) -> int:
    examples, data_files, db_root = _load_examples(args)
    model_path = model_snapshot(args.model)
    client = ModelClient(args.server_url, args.model)
    engine = (
        vllm_engine_info(client, args.model, model_path, _gpu_names())
        if args.engine is Engine.VLLM
        else {"name": Engine.MLX.value}
    )
    config = _run_config(args, model_path, data_files)
    run_dir = RunDir(args.run_dir, config | {"engine": engine})

    model = client if args.engine is Engine.VLLM else _mlx_model(model_path)
    runner: QuestionRunner = _build_runner(
        model,
        model_path,
        args.turn_layout,
        RunConfig(
            db_root=db_root, sampling=sampling_params(args), max_turns=args.max_turns
        ),
    )
    if args.attempts > 1:
        runner = VotingRunner(runner, db_root, args.attempts)
    progress = _Progress(total=len(examples), done=len(run_dir.load_records()))
    print(
        f"run: {args.run_dir}  episodes: {len(examples)}  already done: {progress.done}"
        f"  engine: {args.engine}  concurrency: {args.concurrency}"
        f"  turn layout: {args.turn_layout}  attempts: {args.attempts}"
    )
    records = evaluate(
        examples, runner, run_dir, on_record=progress, concurrency=args.concurrency
    )

    summary = summarize(records)
    (args.run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(format_summary(summary))
    return 0


def _load_examples(args: argparse.Namespace) -> tuple[list[Example], list[Path], Path]:
    """Returns the episodes to run, the data files they came from, and the db root."""
    if args.questions is not None:
        examples = load_questions(args.questions, limit=args.limit)
        return repeat_samples(examples, args.samples), [args.questions], args.data_root
    dev_dir = args.data_root / _BIRD_DEV
    omnisql_json = args.data_root / "dev_bird.json"
    examples = load_bird_dev(
        dev_dir / "dev.json",
        omnisql_json,
        limit=args.limit,
        prompt_variant=args.prompt_variant,
    )
    db_root = args.run_dir / "db_root"
    if not db_root.exists():
        build_bird_dev_root(dev_dir / "dev_databases", db_root)
    data_files = [dev_dir / "dev.json", omnisql_json]
    return repeat_samples(examples, args.samples), data_files, db_root


def sampling_params(args: argparse.Namespace) -> SamplingParams:
    """The run's generation settings: SkyRL's, with the requested temperature."""
    return SamplingParams(temperature=args.temperature)


def vllm_engine_info(
    client: ModelClient, model: str, model_path: Path, gpus: list[str]
) -> dict[str, Any]:
    """Describes the vLLM server for the manifest, after checking what it serves.

    Args:
        client: Talks to the server.
        model: The name requests use; the server must serve it under this name.
        model_path: The local snapshot this run records as model_revision.
        gpus: GPU names on this machine, which the server is assumed to share.

    Raises:
        ServedModelError: If the server does not serve model, or serves it from a
            different snapshot.
    """
    served = {entry["id"]: entry for entry in client.get("/v1/models")["data"]}
    if model not in served:
        raise ServedModelError(f"server serves {sorted(served)}, not {model}")
    root = Path(served[model]["root"])
    # A cache snapshot is named by its commit; any other folder must be the same path.
    same = (
        root.name == model_path.name
        if is_hub_snapshot(model_path)
        else root.resolve() == model_path.resolve()
    )
    if not same:
        raise ServedModelError(f"server serves {root}, not snapshot {model_path}")
    return {
        "name": Engine.VLLM.value,
        "version": client.get("/version")["version"],
        "max_model_len": served[model].get("max_model_len"),
        "gpus": gpus,
    }


def _gpu_names() -> list[str]:
    output = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [line.strip() for line in output.splitlines() if line.strip()]


def _mlx_model(model_path: Path) -> CompletionModel:
    # Imported here: mlx only installs on Apple Silicon, and loading takes a while.
    from dbscout.mlx_model import MlxModel

    return MlxModel(str(model_path))


def _build_runner(
    model: CompletionModel, model_path: Path, layout: TurnLayout, config: RunConfig
) -> EpisodeRunner:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    return EpisodeRunner(model, TurnFormatter(tokenizer, layout), config)


def model_snapshot(model: str) -> Path:
    """Returns the local snapshot folder of model, so the recorded revision is what runs.

    A model that is a local folder is used as it is. The pinned model resolves to its
    pinned commit from the cache: `just model` downloads by commit, which leaves no
    "main" ref in the cache to resolve. Other models resolve "main" and are downloaded
    if they are not in the cache yet.
    """
    if Path(model).is_dir():
        return Path(model).resolve()
    from huggingface_hub import snapshot_download

    pinned = model == QWEN3_4B.repo_id
    revision = QWEN3_4B.revision if pinned else None
    return Path(snapshot_download(model, revision=revision, local_files_only=pinned))


def is_hub_snapshot(model_path: Path) -> bool:
    """Whether model_path is a Hugging Face cache snapshot, named by its commit."""
    return model_path.parent.name == "snapshots"


def weight_hashes(model_path: Path) -> dict[str, str]:
    """SHA-256 of each weight file, which identifies a folder that has no commit."""
    return {
        path.name: sha256_of(path) for path in sorted(model_path.glob("*.safetensors"))
    }


def _run_config(
    args: argparse.Namespace, model_path: Path, data_files: list[Path]
) -> dict[str, Any]:
    sampling = sampling_params(args)
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "model": args.model,
        "model_revision": model_path.name if is_hub_snapshot(model_path) else None,
        "model_sha256": None
        if is_hub_snapshot(model_path)
        else weight_hashes(model_path),
        "data_sha256": {path.name: sha256_of(path) for path in data_files},
        "system_prompt_sha256": system_prompt_sha256(args.prompt_variant),
        "prompt_variant": args.prompt_variant.value,
        "versions": {
            name: importlib.metadata.version(name)
            for name in _CLIENT_PACKAGES[args.engine]
        },
        "sampling": vars(sampling) | {"stop": list(sampling.stop)},
        "max_turns": args.max_turns,
        "turn_layout": args.turn_layout.value,
        "limit": args.limit,
        "questions": None if args.questions is None else str(args.questions),
        "samples": args.samples,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
    } | _vote_config(args.attempts)


def _vote_config(attempts: int) -> dict[str, Any]:
    # Recorded only when voting, so single-try manifests stay as they were and
    # earlier runs still resume.
    if attempts == 1:
        return {}
    return {"attempts": attempts, "vote_rule": FROZEN_BACKUP.name}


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
