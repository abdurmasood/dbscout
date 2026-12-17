from pathlib import Path
from typing import Any

import pytest

from dbscout.cli import (
    Engine,
    ServedModelError,
    _run_config,
    build_parser,
    check_args,
    is_hub_snapshot,
    main,
    model_snapshot,
    needs_hash_seed,
    sampling_params,
    sha256_of,
    vllm_engine_info,
    weight_hashes,
)
from dbscout.data.prompt import PromptVariant, system_prompt_sha256
from dbscout.eval.metrics import format_summary, summarize
from dbscout.eval.pick import FROZEN_BACKUP
from dbscout.eval.turns import TurnLayout


def test_eval_defaults() -> None:
    args = build_parser().parse_args(["eval"])

    assert args.model == "Qwen/Qwen3-4B"
    assert args.data_root == Path.home() / "data" / "sql" / "db_files" / "data"
    assert args.run_dir == Path("runs") / "qwen3-4b-bird-dev"
    assert args.max_turns == 5
    assert args.limit is None
    assert args.engine is Engine.MLX
    assert args.server_url == "http://127.0.0.1:8000"
    assert args.concurrency == 1
    assert args.turn_layout is TurnLayout.CONVERSATION
    assert args.questions is None
    assert args.samples == 1
    assert args.temperature == 0.6
    assert args.prompt_variant is PromptVariant.SKYRL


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


def test_eval_accepts_a_vllm_server_and_concurrency() -> None:
    args = build_parser().parse_args(
        [
            "eval",
            "--engine",
            "vllm",
            "--server-url",
            "http://gpu:9000",
            "--concurrency",
            "32",
        ]
    )

    check_args(args)
    assert args.engine is Engine.VLLM
    assert args.server_url == "http://gpu:9000"
    assert args.concurrency == 32


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["eval", "--concurrency", "4"], "needs --engine vllm"),
        (["eval", "--engine", "vllm", "--concurrency", "0"], "at least 1"),
    ],
)
def test_rejects_concurrency_that_cannot_run(argv: list[str], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        check_args(build_parser().parse_args(argv))


def test_main_exits_with_usage_error_for_concurrent_mlx(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["eval", "--concurrency", "4"])

    assert exit_info.value.code == 2
    assert "needs --engine vllm" in capsys.readouterr().err


SNAPSHOT = Path("/hf/models--Qwen--Qwen3-4B/snapshots/1cfa9a72")


class FakeServer:
    """Stands in for ModelClient.get, answering vLLM's info endpoints."""

    def __init__(self, models: list[dict[str, Any]]) -> None:
        self._replies = {"/v1/models": {"data": models}, "/version": {"version": "9.9"}}

    def get(self, path: str) -> dict[str, Any]:
        return self._replies[path]


def test_vllm_engine_info_records_version_gpu_and_context() -> None:
    server = FakeServer(
        [{"id": "Qwen/Qwen3-4B", "root": str(SNAPSHOT), "max_model_len": 40960}]
    )

    info = vllm_engine_info(server, "Qwen/Qwen3-4B", SNAPSHOT, ["RTX 4090"])

    assert info == {
        "name": "vllm",
        "version": "9.9",
        "max_model_len": 40960,
        "gpus": ["RTX 4090"],
    }


def test_vllm_engine_info_rejects_a_server_without_the_model() -> None:
    server = FakeServer([{"id": "other", "root": str(SNAPSHOT)}])

    with pytest.raises(ServedModelError, match="not Qwen/Qwen3-4B"):
        vllm_engine_info(server, "Qwen/Qwen3-4B", SNAPSHOT, [])


def test_vllm_engine_info_rejects_a_different_snapshot() -> None:
    other = SNAPSHOT.parent / "0000000"
    server = FakeServer([{"id": "Qwen/Qwen3-4B", "root": str(other)}])

    with pytest.raises(ServedModelError, match="not snapshot"):
        vllm_engine_info(server, "Qwen/Qwen3-4B", SNAPSHOT, [])


def test_model_snapshot_resolves_the_pinned_model_by_its_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `just model` downloads by commit, so the cache has no "main" ref to resolve.
    calls: list[tuple[str, str | None]] = []

    def fake_snapshot_download(repo_id: str, revision: str | None, **_: Any) -> str:
        calls.append((repo_id, revision))
        return f"/hf/{revision}"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    assert model_snapshot("Qwen/Qwen3-4B") == Path(
        "/hf/1cfa9a7208912126459214e8b04321603b3df60c"
    )
    model_snapshot("someone/other-model")
    assert calls[1] == ("someone/other-model", None)


def test_model_snapshot_downloads_other_hub_models_but_not_the_pinned_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A published model, such as the trained one, is not in a fresh cache yet.
    local_only: dict[str, bool] = {}

    def fake_snapshot_download(repo_id: str, **kwargs: Any) -> str:
        local_only[repo_id] = kwargs["local_files_only"]
        return f"/hf/{repo_id}"

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot_download)

    model_snapshot("Qwen/Qwen3-4B")
    model_snapshot("someone/other-model")

    assert local_only == {"Qwen/Qwen3-4B": True, "someone/other-model": False}


def test_model_snapshot_uses_a_local_folder_as_it_is(tmp_path: Path) -> None:
    export = tmp_path / "global_step_30" / "policy"
    export.mkdir(parents=True)

    assert model_snapshot(str(export)) == export.resolve()


def test_is_hub_snapshot_tells_cache_snapshots_from_other_folders() -> None:
    assert is_hub_snapshot(SNAPSHOT)
    assert not is_hub_snapshot(Path("/runs/exports/global_step_30/policy"))


def test_vllm_engine_info_accepts_a_local_folder_served_by_its_path() -> None:
    export = Path("/runs/exports/global_step_30/policy")
    server = FakeServer([{"id": str(export), "root": str(export)}])

    info = vllm_engine_info(server, str(export), export, [])

    assert info["name"] == "vllm"


def test_vllm_engine_info_rejects_another_folder_with_the_same_name() -> None:
    export = Path("/runs/exports/global_step_30/policy")
    earlier = Path("/runs/exports/global_step_25/policy")
    server = FakeServer([{"id": str(export), "root": str(earlier)}])

    with pytest.raises(ServedModelError, match="not snapshot"):
        vllm_engine_info(server, str(export), export, [])


def test_weight_hashes_cover_each_safetensors_file(tmp_path: Path) -> None:
    (tmp_path / "model-00001-of-00002.safetensors").write_bytes(b"a")
    (tmp_path / "model-00002-of-00002.safetensors").write_bytes(b"b")
    (tmp_path / "config.json").write_text("{}")

    hashes = weight_hashes(tmp_path)

    assert hashes == {
        "model-00001-of-00002.safetensors": sha256_of(
            tmp_path / "model-00001-of-00002.safetensors"
        ),
        "model-00002-of-00002.safetensors": sha256_of(
            tmp_path / "model-00002-of-00002.safetensors"
        ),
    }


def test_eval_keeps_the_single_message_layout_behind_one_option() -> None:
    args = build_parser().parse_args(["eval", "--turn-layout", "single-message"])

    assert args.turn_layout is TurnLayout.SINGLE_MESSAGE


@pytest.mark.parametrize("layout", list(TurnLayout))
def test_manifest_records_the_turn_layout(layout: TurnLayout, tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(
        ["eval", "--engine", "vllm", "--turn-layout", layout.value]
    )

    config = _run_config(args, SNAPSHOT, [data])

    assert config["turn_layout"] == layout.value


def test_eval_accepts_a_training_parquet_and_several_samples() -> None:
    args = build_parser().parse_args(
        ["eval", "--questions", "sample200.parquet", "--samples", "5"]
    )

    check_args(args)
    assert args.questions == Path("sample200.parquet")
    assert args.samples == 5


def test_rejects_fewer_than_one_sample() -> None:
    args = build_parser().parse_args(["eval", "--samples", "0"])

    with pytest.raises(ValueError, match="--samples must be at least 1"):
        check_args(args)


def test_manifest_records_the_questions_file_and_samples(tmp_path: Path) -> None:
    data = tmp_path / "sample200.parquet"
    data.write_bytes(b"PAR1")
    args = build_parser().parse_args(
        ["eval", "--engine", "vllm", "--questions", str(data), "--samples", "5"]
    )

    config = _run_config(args, SNAPSHOT, [data])

    assert config["questions"] == str(data)
    assert config["samples"] == 5
    assert config["data_sha256"] == {"sample200.parquet": sha256_of(data)}


def test_manifest_records_bird_dev_runs_as_one_sample_without_a_questions_file(
    tmp_path: Path,
) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(["eval", "--engine", "vllm"])

    config = _run_config(args, SNAPSHOT, [data])

    assert config["questions"] is None
    assert config["samples"] == 1


def test_default_manifest_keeps_skyrls_prompt_hash_and_sampling(tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(["eval", "--engine", "vllm"])

    config = _run_config(args, SNAPSHOT, [data])

    assert config["system_prompt_sha256"] == (
        "ccf3eb3a1a2f665c0abb08796216e05d0c615e758daf5c6b49f6fac938b37376"
    )
    assert config["prompt_variant"] == "skyrl"
    assert config["sampling"] == {
        "max_tokens": 3000,
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 0,
        "stop": ["</sql>", "</solution>"],
    }


def test_manifest_records_greedy_temperature(tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(["eval", "--engine", "vllm", "--temperature", "0"])

    config = _run_config(args, SNAPSHOT, [data])

    assert config["sampling"]["temperature"] == 0.0
    assert config["sampling"]["top_p"] == 0.95


def test_manifest_records_the_prompt_variant_and_its_hash(tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(
        ["eval", "--engine", "vllm", "--prompt-variant", "check-final-sql"]
    )

    config = _run_config(args, SNAPSHOT, [data])

    assert config["prompt_variant"] == "check-final-sql"
    assert config["system_prompt_sha256"] == system_prompt_sha256(
        PromptVariant.CHECK_FINAL_SQL
    )
    assert config["sampling"]["temperature"] == 0.6


def test_rejects_a_negative_temperature() -> None:
    args = build_parser().parse_args(["eval", "--temperature", "-0.1"])

    with pytest.raises(ValueError, match="--temperature must not be negative"):
        check_args(args)


def test_rejects_a_prompt_variant_for_a_training_parquet() -> None:
    args = build_parser().parse_args(
        ["eval", "--questions", "q.parquet", "--prompt-variant", "check-final-sql"]
    )

    with pytest.raises(ValueError, match="--prompt-variant only applies to BIRD dev"):
        check_args(args)


def test_greedy_flag_sets_the_episodes_sampling_temperature() -> None:
    args = build_parser().parse_args(["eval", "--temperature", "0"])

    params = sampling_params(args)

    assert params.temperature == 0.0
    assert (params.top_p, params.top_k, params.max_tokens) == (0.95, 0, 3000)


def test_eval_answers_once_by_default() -> None:
    args = build_parser().parse_args(["eval"])

    assert args.attempts == 1


def test_eval_rejects_fewer_than_one_attempt() -> None:
    args = build_parser().parse_args(["eval", "--attempts", "0"])

    with pytest.raises(ValueError, match="--attempts must be at least 1"):
        check_args(args)


def test_single_try_manifest_has_no_vote_settings(tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(["eval", "--engine", "vllm"])

    config = _run_config(args, SNAPSHOT, [data])

    assert "attempts" not in config
    assert "vote_rule" not in config


def test_manifest_records_the_attempts_and_vote_rule(tmp_path: Path) -> None:
    data = tmp_path / "dev.json"
    data.write_text("[]")
    args = build_parser().parse_args(["eval", "--engine", "vllm", "--attempts", "5"])

    config = _run_config(args, SNAPSHOT, [data])

    assert config["attempts"] == 5
    assert config["vote_rule"] == FROZEN_BACKUP.name
