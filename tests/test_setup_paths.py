from pathlib import Path

import pytest

from dbscout.setup.paths import DataLayout, hub_cache_dir, snapshot_dir
from dbscout.setup.pins import OMNISQL_DATABASES, QWEN3_4B, SKYRL_QUESTIONS, RepoType


def test_data_folder_defaults_to_data_sql_in_home() -> None:
    layout = DataLayout.from_env({})

    assert layout.root == Path.home() / "data" / "sql"


def test_empty_data_folder_setting_uses_the_default() -> None:
    layout = DataLayout.from_env({"DBSCOUT_DATA": ""})

    assert layout.root == Path.home() / "data" / "sql"


def test_data_folder_setting_expands_home() -> None:
    layout = DataLayout.from_env({"DBSCOUT_DATA": "~/elsewhere"})

    assert layout.root == Path.home() / "elsewhere"


def test_relative_data_folder_is_made_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    layout = DataLayout.from_env({"DBSCOUT_DATA": "data"})

    assert layout.root == tmp_path / "data"


def test_layout_keeps_the_existing_folder_structure(tmp_path: Path) -> None:
    layout = DataLayout(tmp_path)

    assert layout.data_zip == tmp_path / "db_files" / "data.zip"
    assert layout.bird_dev_json == (
        tmp_path / "db_files" / "data" / "bird" / "dev_20240627" / "dev.json"
    )
    assert layout.omnisql_dev_json == tmp_path / "db_files" / "data" / "dev_bird.json"
    assert layout.bird_dev_root == tmp_path / "db_files" / "bird_dev_root"


def test_hub_cache_prefers_hf_hub_cache_then_hf_home_then_xdg(tmp_path: Path) -> None:
    hub, home, xdg = tmp_path / "hub", tmp_path / "home", tmp_path / "xdg"
    every_setting = {
        "HF_HUB_CACHE": str(hub),
        "HF_HOME": str(home),
        "XDG_CACHE_HOME": str(xdg),
    }

    assert hub_cache_dir(every_setting) == hub
    assert hub_cache_dir({"HF_HOME": str(home), "XDG_CACHE_HOME": str(xdg)}) == (
        home / "hub"
    )
    assert hub_cache_dir({"XDG_CACHE_HOME": str(xdg)}) == xdg / "huggingface" / "hub"
    assert hub_cache_dir({}) == Path.home() / ".cache" / "huggingface" / "hub"


def test_snapshot_dir_uses_the_cache_layout_and_pinned_revision(
    tmp_path: Path,
) -> None:
    assert snapshot_dir(tmp_path, QWEN3_4B) == (
        tmp_path
        / "models--Qwen--Qwen3-4B"
        / "snapshots"
        / "1cfa9a7208912126459214e8b04321603b3df60c"
    )


def test_every_pin_is_a_full_commit_hash() -> None:
    for repo in (SKYRL_QUESTIONS, OMNISQL_DATABASES, QWEN3_4B):
        assert len(repo.revision) == 40
        assert all(char in "0123456789abcdef" for char in repo.revision)


def test_datasets_and_model_have_the_right_repo_types() -> None:
    assert SKYRL_QUESTIONS.repo_type is RepoType.DATASET
    assert OMNISQL_DATABASES.repo_type is RepoType.DATASET
    assert QWEN3_4B.repo_type is RepoType.MODEL
