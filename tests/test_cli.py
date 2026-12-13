from pathlib import Path

from dbscout.cli import build_parser, needs_hash_seed, sha256_of
from dbscout.eval.metrics import format_summary, summarize


def test_eval_defaults() -> None:
    args = build_parser().parse_args(["eval"])

    assert args.model == "Qwen/Qwen3-4B"
    assert args.data_root == Path.home() / "data" / "sql" / "db_files" / "data"
    assert args.run_dir == Path("runs") / "qwen3-4b-bird-dev"
    assert args.max_turns == 5
    assert args.limit is None


def test_eval_accepts_overrides() -> None:
    args = build_parser().parse_args(
        ["eval", "--limit", "5", "--run-dir", "runs/smoke", "--max-turns", "6"]
    )

    assert args.limit == 5
    assert args.run_dir == Path("runs/smoke")
    assert args.max_turns == 6


def test_restarts_unless_hash_seed_is_zero() -> None:
    assert needs_hash_seed({}) is True
    assert needs_hash_seed({"PYTHONHASHSEED": "random"}) is True
    assert needs_hash_seed({"PYTHONHASHSEED": "0"}) is False


def test_sha256_of_file(tmp_path: Path) -> None:
    path = tmp_path / "data.json"
    path.write_text("abc")

    assert sha256_of(path) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_format_summary_lists_every_metric_per_group() -> None:
    records = [
        {
            "difficulty": "simple",
            "reward": 1.0,
            "answer_correct": True,
            "format_ok": True,
            "tool_calls": 2,
            "sql_errors": 1,
        }
    ]

    text = format_summary(summarize(records))

    assert "overall" in text and "simple" in text
    assert "SkyRL correct 100.0%" in text
    assert "invalid SQL 50.0%" in text
