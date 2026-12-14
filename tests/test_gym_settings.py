import pytest

from dbscout.gym.settings import GymSettings, split_overrides


def test_splits_gym_settings_from_skyrl_overrides_in_order() -> None:
    args = ["trainer.epochs=1", "dbscout.waste_penalty=0.05", "generator.max_turns=6"]

    gym, skyrl = split_overrides(args)

    assert gym == {"waste_penalty": 0.05}
    assert skyrl == ["trainer.epochs=1", "generator.max_turns=6"]


def test_rejects_an_unknown_gym_setting() -> None:
    with pytest.raises(ValueError, match="unknown gym setting"):
        split_overrides(["dbscout.bonus=1"])


def test_waste_penalty_defaults_to_off() -> None:
    assert GymSettings(db_path="/data").waste_penalty == 0.0


def test_settings_reject_a_large_waste_penalty() -> None:
    with pytest.raises(ValueError, match="waste penalty"):
        GymSettings(db_path="/data", waste_penalty=0.5)
