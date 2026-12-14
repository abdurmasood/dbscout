import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "train" / "zero_signal.py"
_spec = importlib.util.spec_from_file_location("zero_signal", _SCRIPT)
assert _spec and _spec.loader
zero_signal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(zero_signal)


def test_counts_groups_whose_samples_all_have_zero_advantage() -> None:
    advantages = [
        *[0.0, 0.0, 0.0, 0.0, 0.0],  # all five scored the same
        *[1.6, -0.4, -0.4, -0.4, -0.4],  # one right, four wrong
        *[0.0, 0.0, 0.0, 0.0, 0.0],
    ]

    signal = zero_signal.step_signal(7, advantages, 5)

    assert (signal.step, signal.groups, signal.zero_signal_groups) == (7, 3, 2)
    assert signal.max_group_mean_abs == pytest.approx(0.0, abs=1e-9)
    assert signal.tsv().split("\t")[:4] == ["7", "3", "2", "0.6667"]


def test_float_noise_is_not_signal_but_small_advantages_are() -> None:
    advantages = [1e-9, -1e-9, 0.0, 0.0, 0.0, 0.01, -0.01, 0.0, 0.0, 0.0]

    assert zero_signal.step_signal(1, advantages, 5).zero_signal_groups == 1


def test_misaligned_groups_show_a_nonzero_group_mean() -> None:
    aligned = [1.0, -1.0, -1.0, 1.0]
    shifted = aligned[1:] + aligned[:1]

    assert zero_signal.step_signal(1, aligned, 2).max_group_mean_abs == 0.0
    assert zero_signal.step_signal(1, shifted, 2).max_group_mean_abs == 1.0


def test_refuses_a_sample_count_that_is_not_a_multiple_of_n() -> None:
    with pytest.raises(ValueError, match="not a multiple of 5"):
        zero_signal.step_signal(1, [0.0] * 7, 5)
