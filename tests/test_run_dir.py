import json
from pathlib import Path

import pytest

from dbscout.eval.run_dir import RunDir, RunMismatchError

CONFIG = {"model": "Qwen/Qwen3-4B", "max_turns": 5}


def test_writes_manifest_with_config_on_first_open(tmp_path: Path) -> None:
    RunDir(tmp_path / "run", CONFIG)

    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text())
    assert manifest["config"] == CONFIG
    assert "created_at" in manifest


def test_reopening_with_the_same_config_keeps_existing_records(tmp_path: Path) -> None:
    RunDir(tmp_path / "run", CONFIG).append({"example_id": "a"})

    reopened = RunDir(tmp_path / "run", CONFIG)

    assert reopened.load_records() == [{"example_id": "a"}]


def test_refuses_to_resume_with_a_different_config(tmp_path: Path) -> None:
    RunDir(tmp_path / "run", CONFIG)

    with pytest.raises(RunMismatchError, match="max_turns"):
        RunDir(tmp_path / "run", {**CONFIG, "max_turns": 6})


def test_drops_a_partly_written_last_line_from_an_interrupted_run(
    tmp_path: Path,
) -> None:
    run = RunDir(tmp_path / "run", CONFIG)
    run.append({"example_id": "a"})
    with (tmp_path / "run" / "episodes.jsonl").open("a") as file:
        file.write('{"example_id": "b", "rew')

    records = RunDir(tmp_path / "run", CONFIG).load_records()

    assert records == [{"example_id": "a"}]
    run.append({"example_id": "c"})
    assert [r["example_id"] for r in run.load_records()] == ["a", "c"]
