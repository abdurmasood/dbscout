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

## On a Linux GPU

The same harness runs against a vLLM server, many questions at once. After `just setup`:

```sh
just serve                                 # vLLM on port 8000; installs the vllm extra (Linux only)
uv run dbscout eval --engine vllm --concurrency 32 --run-dir runs/qwen3-4b-bird-dev-vllm
```

`dbscout eval` checks that the server serves the same Qwen3-4B snapshot, and records the vLLM version and GPU in the run's `manifest.json`. Sampling matches the Mac run: temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn.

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
