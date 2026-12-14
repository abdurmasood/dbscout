import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "train" / "reward_log.py"
_spec = importlib.util.spec_from_file_location("reward_log", _SCRIPT)
assert _spec and _spec.loader
reward_log = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reward_log)

# Shaped like SkyRL's colorized loguru output, forwarded by Ray to the driver.
LOG = """\
(skyrl_entrypoint pid=123) \x1b[32m2026-12-15 01:00:00.000\x1b[0m | \x1b[1mINFO    \x1b[0m | \
skyrl.train.trainer:postprocess_generator_output:1102 - \x1b[1mreward/avg_pass_at_5: 0.40625, \
reward/avg_raw_reward: -0.721875, reward/mean_positive_reward: 1.0\x1b[0m
(skyrl_entrypoint pid=123) INFO | some other line with reward/avg_raw_reward in it
Training Batches Processed:   3%|▎         | 1/30
(skyrl_entrypoint pid=123) INFO | reward/avg_pass_at_5: 0.5, reward/avg_raw_reward: 0.1, \
reward/mean_positive_reward: 1.0
"""


def test_numbers_steps_in_order_and_strips_color() -> None:
    rewards = list(reward_log.parse_rewards(LOG.splitlines()))

    assert [r.step for r in rewards] == [1, 2]
    assert rewards[0].avg_raw_reward == pytest.approx(-0.721875)
    assert rewards[0].avg_pass_at_n == pytest.approx(0.40625)
    assert rewards[0].n == 5
    assert rewards[1].avg_raw_reward == pytest.approx(0.1)


def test_writes_a_tsv_with_a_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "train.log"
    log.write_text(LOG)

    assert reward_log.main([str(log)]) == 0

    assert capsys.readouterr().out.splitlines() == [
        reward_log.HEADER,
        "1\t-0.7219\t0.4062\t1.0000\t5",
        "2\t0.1000\t0.5000\t1.0000\t5",
    ]


def test_an_empty_log_gives_only_the_header(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = tmp_path / "train.log"
    log.write_text("starting ray\n")

    reward_log.main([str(log)])

    assert capsys.readouterr().out.splitlines() == [reward_log.HEADER]
