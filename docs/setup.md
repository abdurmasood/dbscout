# Setup

**Requirements:** an Apple Silicon Mac (the baseline runs Qwen3-4B with MLX), [uv](https://docs.astral.sh/uv/), [just](https://just.systems/), and about 33 GB of free disk (32 GB of downloads plus 1 GB of headroom).

```sh
git clone https://github.com/abdurmasood/dbscout && cd dbscout
just setup
```

`just setup` runs the steps below in order. Every step is safe to rerun: it skips anything already present and complete, and never downloads a file twice. Each recipe is one command, so you can run it without `just`.

| Step | What it does | Without `just` |
|---|---|---|
| `just deps` | Installs the dependencies | `uv sync` |
| `just disk` | Fails early if the disk can't hold what still has to be downloaded | `uv run python -m dbscout.setup disk` |
| `just data` | Downloads SkyRL's questions and OmniSQL's databases (`data.zip`, 22.2 GB) | `uv run python -m dbscout.setup data` |
| `just bird-dev` | Unzips only BIRD dev from `data.zip`, builds the database root SkyRL reads, and makes the databases read-only | `uv run python -m dbscout.setup bird-dev` |
| `just model` | Downloads Qwen3-4B (8.1 GB) | `uv run python -m dbscout.setup model` |
| `just check` | Runs the tests, then grades each BIRD dev question's correct SQL against itself and prints PASS or FAIL | `uv run pytest && uv run python -m dbscout.setup check` |

`just check` expects 1,532 of the 1,534 questions to score 1.0. The other two, `bird-dev-518` and `bird-dev-701`, can't be scored: their correct SQL runs past SkyRL's 30 s grading timeout.

## Test the trained model

The saved model is on Hugging Face: [`abdurrafeymasood/dbscout-qwen3-4b`](https://huggingface.co/abdurrafeymasood/dbscout-qwen3-4b). After `just setup`:

```sh
uv run dbscout eval --model abdurrafeymasood/dbscout-qwen3-4b --limit 2   # the first 2 questions
```

The first run downloads its weights into the Hugging Face cache: float32, one 17.6 GB file, so it needs that much more free disk. Drop `--limit 2` to score all 1,534 questions.

## On a Linux GPU

The same harness runs against a vLLM server, many questions at once. After `just setup`:

```sh
just serve                                 # vLLM on port 8000; installs the vllm extra (Linux only)
uv run dbscout eval --engine vllm --concurrency 32 --run-dir runs/qwen3-4b-bird-dev-vllm
```

`dbscout eval` checks that the server serves the same Qwen3-4B snapshot, and records the vLLM version and GPU in the run's `manifest.json`. Sampling matches the Mac run: temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn.

## Train

The saved model came from 70 GRPO steps on BIRD train plus Spider, checked every 10 steps on 10 BIRD train databases kept out of training. It ran on a RunPod pod with 8 H100 SXM GPUs: 266 minutes and $155.83, 29 of those minutes spent waiting between restarts ([lab log](lab-log.md#p2-ninth-launch-run-8b-again-with-a-new-seed-run-9-bird-dev-603)). The same recipe with seed 42 took 224 minutes and $130.82; its weights were not kept.

Set up the pod as in the [runbook](qwen3-small-run.md#runbook), then train:

```sh
GYM=dbscout TRAIN_SET=bird MAX_STEPS=70 EVAL_INTERVAL=10 KEEP_EXPORTS=30 EVAL_SAMPLES=5 \
BIRD_TRAIN_FILE=$DBSCOUT_DATA/bird_train/train_bird_spider.parquet \
VAL_FILE=$DBSCOUT_DATA/bird_train/heldout_dbs.parquet scripts/train/qwen3_4b_small.sh trainer.seed=9
```

Then score the step-70 export on BIRD dev: `scripts/train/score_bird_dev.sh <run folder>/exports/global_step_70/policy`.

`just setup` makes neither input file; copy both to the pod before `pod_setup.sh`. They are built from BIRD train and Spider train, after screening the base model on each question (5 answers, kept if they score differently). The screens ran on RTX 4090 pods for $28.27 in all. Each script's header has its exact command:

1. `scripts/train/build_bird_train.py`: BIRD train in SkyRL's format. Its databases come from data.zip: `uv run python -m dbscout.setup bird-train-dbs` (32.4 GB).
2. Screen it ([log](lab-log.md#p2-question-screen-base-qwen3-4b-on-all-of-bird-train-5-samples-each)): `shard_questions.py`, `screen_pod.sh`, `merge_shards.py`, `score_groups.py`, `select_learnable.py` → `train_learnable.parquet`.
3. `scripts/train/split_heldout_dbs.py` → `train_minus_heldout_dbs.parquet` and `heldout_dbs.parquet`.
4. `scripts/train/fetch_spider.py` (Spider's questions and databases, from data.zip) and `build_spider_train.py`: Spider train, screened the same way ([log](lab-log.md#p2-spider-full-screen-base-qwen3-4b-on-the-other-6157-spider-train-questions-5-samples-each)).
5. `scripts/train/merge_train_sets.py` → `train_bird_spider.parquet` (3,505 questions).

## Turn layout

By default each SQL result goes back to the model as its own user message, built with the model's chat template, as SkyRL trains with `generator.use_conversation_multi_turn=true`. `--turn-layout single-message` appends everything to one assistant message instead, the layout of the first baselines; each run's `manifest.json` records which one it used.

## Where files go

Set `DBSCOUT_DATA` to move the data folder, and `HF_HOME` to move the model.

```
$DBSCOUT_DATA                                 default ~/data/sql
├── train.parquet, validation.parquet         SkyRL's questions
└── db_files/
    ├── data.zip                              OmniSQL's databases
    ├── data/
    │   ├── dev_bird.json                     BIRD dev schema text, from OmniSQL
    │   └── bird/dev_20240627/                BIRD dev questions and databases
    └── bird_dev_root/                        links to the dev databases; SkyRL's db_root

~/.cache/huggingface/hub/models--Qwen--Qwen3-4B/   the model
```

## Pinned versions

Every download is fixed to one commit, in [`src/dbscout/setup/pins.py`](../src/dbscout/setup/pins.py):

| Repo | Revision |
|---|---|
| [`NovaSky-AI/SkyRL-SQL-653-data-newfmt`](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt) (dataset) | `7e5e6655320dcc6cc476afe98acfa276aadf8854` |
| [`seeklhy/OmniSQL-datasets`](https://huggingface.co/datasets/seeklhy/OmniSQL-datasets) (dataset) | `e1db8bb10ef11f92eacd8d87801d716ba0e9e9be` |
| [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (model) | `1cfa9a7208912126459214e8b04321603b3df60c` |

## Charts

The README's chart is drawn from numbers in [results.md](results.md):

```sh
uv run --with matplotlib python scripts/plot_readme_charts.py
```
