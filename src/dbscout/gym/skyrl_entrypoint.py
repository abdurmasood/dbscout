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

With trainer.dump_data_batch=true it also writes each step's per-sample rewards next
to the batch dump (dbscout.gym.step_scores): SkyRL drops them from the batch before
dumping it.
"""

import functools
import sys
from pathlib import Path

import ray
from skyrl.backends.skyrl_train.training_batch import TrainingInputBatch
from skyrl.train.config import SkyRLTrainConfig
from skyrl.train.dataset import PromptDataset
from skyrl.train.entrypoints.main_base import BasePPOExp, validate_cfg
from skyrl.train.trainer import RayPPOTrainer
from skyrl.train.utils import initialize_ray
from skyrl_gym.envs import register

from dbscout.gym import step_scores
from dbscout.gym.env import ENV_ID, create_env
from dbscout.gym.settings import GymSettings, split_overrides


class ScoreSavingTrainer(RayPPOTrainer):
    """SkyRL's trainer; also saves each step's per-sample rewards beside its dump."""

    def compute_advantages_and_returns(
        self, data: TrainingInputBatch
    ) -> TrainingInputBatch:
        # Called once per training step, before SkyRL pops "rewards" and "uids" and
        # dumps the batch. Each sample's reward sits on one token, so the row sum is it.
        if self.cfg.trainer.dump_data_batch:
            scores = step_scores.step_scores(
                self.global_step,
                data["rewards"].sum(dim=-1).tolist(),
                data.metadata["uids"],
                data.metadata.get("pad_size", 0),
            )
            folder = Path(self.cfg.trainer.export_path) / "dumped_data"
            step_scores.save(scores, folder)
        return super().compute_advantages_and_returns(data)


class DbscoutPPOExp(BasePPOExp):
    """SkyRL's experiment, with every row sent to environment.env_class."""

    def get_trainer(
        self,
        cfg,
        tracker,
        tokenizer,
        train_dataset,
        eval_dataset,
        inference_engine_client,
        generator,
        colocate_pg,
    ) -> ScoreSavingTrainer:
        return ScoreSavingTrainer(
            cfg=cfg,
            tracker=tracker,
            tokenizer=tokenizer,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            inference_engine_client=inference_engine_client,
            generator=generator,
            colocate_pg=colocate_pg,
        )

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
