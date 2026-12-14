"""SkyRL v0.3.0's trainer with dbscout's gym; runs on the pod only.

Imports SkyRL's trainer, which only the pod's SkyRL venv has, so nothing on the Mac
imports this module. scripts/train/qwen3_4b_small.sh runs it with GYM=dbscout, in
place of skyrl.train.entrypoints.main_base:

    $SKYRL_VENV/bin/python -m dbscout.gym.skyrl_entrypoint <SkyRL overrides> \
        environment.env_class=dbscout_sql [dbscout.waste_penalty=0.05]

with PYTHONPATH=<repo>/src and SKYRL_PYTHONPATH_EXPORT=1, so Ray's workers can
import dbscout too. Follows SkyRL's own pattern for a custom env
(examples/train/multiply/main_multiply.py): register it inside the Ray task that
runs the trainer, where the generator calls skyrl_gym.make.
"""

import functools
import sys

import ray
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.dataset import PromptDataset
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.utils import initialize_ray
from skyrl_gym.envs import register

from dbscout.gym.env import ENV_ID, create_env
from dbscout.gym.settings import GymSettings, split_overrides


class DbscoutPPOExp(BasePPOExp):
    """SkyRL's experiment, with every row sent to environment.env_class."""

    def get_train_dataset(self) -> PromptDataset:
        return _use_configured_env(super().get_train_dataset())

    def get_eval_dataset(self) -> PromptDataset | None:
        dataset = super().get_eval_dataset()
        return None if dataset is None else _use_configured_env(dataset)


def _use_configured_env(dataset: PromptDataset) -> PromptDataset:
    # A row's own env_class beats environment.env_class (prepare_generator_input in
    # skyrl/train/generators/utils.py), and every row of SkyRL's and dbscout's
    # parquet files says "text2sql". Without the column, the config decides.
    if "env_class" in dataset.dataframe.column_names:
        dataset.dataframe = dataset.dataframe.remove_columns("env_class")
    return dataset


@ray.remote(num_cpus=1)
def skyrl_entrypoint(cfg: SkyRLTrainConfig, settings: GymSettings) -> None:
    register(id=ENV_ID, entry_point=functools.partial(create_env, settings))
    DbscoutPPOExp(cfg).run()


def main() -> None:
    gym_overrides, skyrl_overrides = split_overrides(sys.argv[1:])
    cfg = SkyRLTrainConfig.from_cli_overrides(skyrl_overrides)
    validate_cfg(cfg)
    if cfg.environment.env_class != ENV_ID:
        raise ValueError(
            f"environment.env_class must be {ENV_ID}, not {cfg.environment.env_class}"
        )
    settings = GymSettings(
        db_path=cfg.environment.skyrl_gym.text2sql.db_path, **gym_overrides
    )
    initialize_ray(cfg)
    ray.get(skyrl_entrypoint.remote(cfg, settings))


if __name__ == "__main__":
    main()
