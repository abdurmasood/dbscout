from pathlib import Path

import pytest

from dbscout.setup.__main__ import main


@pytest.fixture
def empty_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Points the data folder and Hugging Face cache at empty folders."""
    monkeypatch.setenv("DBSCOUT_DATA", str(tmp_path / "sql"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    return tmp_path


def test_disk_step_fails_clearly_when_the_disk_is_too_small(
    empty_setup: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 10**9)

    exit_code = main(["disk"])

    assert exit_code == 1
    error = capsys.readouterr().err
    assert "Not enough free disk space" in error
    # 22.2 GB data.zip + 1.7 GB BIRD dev + 8.1 GB model + parquet files
    assert "needs 32.0 GB" in error


def test_disk_step_passes_when_the_disk_is_big_enough(
    empty_setup: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("dbscout.setup.disk._free_bytes", lambda _: 10**12)

    assert main(["disk"]) == 0


def test_check_asks_for_bird_dev_first(
    empty_setup: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["check"]) == 1
    assert "run `just bird-dev` first" in capsys.readouterr().err
