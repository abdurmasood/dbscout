# dbscout

Given a database it has never seen and a question, return the correct answer in as few query calls as possible.

See [docs/implementation-plan.md](docs/implementation-plan.md) for the phased build plan.

## Results

Multi-turn RL (GRPO) on Qwen3-4B took BIRD dev from 58.5% to 60.6% in run 8b and to 60.3% in run 9, the same recipe with a new seed. The gain held across both seeds: +2.09 (SE 0.85) and +1.83 (SE 0.82) points over the base model, paired by question, and +1.96 averaged (SE 0.74).

![BIRD dev answer accuracy by training run, against base Qwen3-4B at 58.5%](docs/img/bird_dev_by_run.svg)

| BIRD dev | Questions | Base Qwen3-4B | Run 8b | Run 9 |
|---|---:|---:|---:|---:|
| **Overall** | 1,534 | 58.5% | **60.6%** | **60.3%** |
| Simple | 925 | 66.3% | 67.9% | 68.3% |
| Moderate | 464 | 49.6% | 50.6% | 49.8% |
| Challenging | 145 | 37.2% | 45.5% | 42.8% |

Score on 204 questions from 10 BIRD train databases held out of training:

![Held-out-databases score by training step: run 8b 52.1% at step 0 to 58.7% at step 70, run 9 54.1% to 58.9%](docs/img/heldout_by_step.svg)

- Training on BIRD train alone (runs 5–7) left BIRD dev at 58.0–58.6%. Run 7's held-back questions rose 4.5 points, but they came from its training databases.
- Adding Spider's questions from 135 more databases (runs 8b and 9) raised it. The two seeds differ by −0.26 points (SE 0.77), within noise.
- The held-out databases rose with BIRD dev in both runs, but not at the same pace: run 8b was up 5.98 points by step 20, run 9 only 0.39 (4.80 by step 70). A check at step 20 or 30 is too early to judge a run.

Settings, costs and every run: [docs/results.md](docs/results.md). Charts: `uv run --with matplotlib python scripts/plot_readme_charts.py`.

Full write-up: [docs/report.md](docs/report.md).

## Setup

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

**On a Linux GPU.** The same harness runs against a vLLM server, many questions at once. After `just setup`:

```sh
just serve                                 # vLLM on port 8000; installs the vllm extra (Linux only)
uv run dbscout eval --engine vllm --concurrency 32 --run-dir runs/qwen3-4b-bird-dev-vllm
```

`dbscout eval` checks that the server serves the same Qwen3-4B snapshot, and records the vLLM version and GPU in the run's `manifest.json`. Sampling matches the Mac run: temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn.

**Turn layout.** By default each SQL result goes back to the model as its own user message, built with the model's chat template, as SkyRL trains with `generator.use_conversation_multi_turn=true`. `--turn-layout single-message` appends everything to one assistant message instead, the layout of the first baselines; each run's `manifest.json` records which one it used.

**Where files go.** Set `DBSCOUT_DATA` to move the data folder, and `HF_HOME` to move the model.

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

**Pinned versions.** Every download is fixed to one commit, in [`src/dbscout/setup/pins.py`](src/dbscout/setup/pins.py):

| Repo | Revision |
|---|---|
| [`NovaSky-AI/SkyRL-SQL-653-data-newfmt`](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt) (dataset) | `7e5e6655320dcc6cc476afe98acfa276aadf8854` |
| [`seeklhy/OmniSQL-datasets`](https://huggingface.co/datasets/seeklhy/OmniSQL-datasets) (dataset) | `e1db8bb10ef11f92eacd8d87801d716ba0e9e9be` |
| [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (model) | `1cfa9a7208912126459214e8b04321603b3df60c` |

## Behaviors to train (via RL)

```
1. Explore      → look at tables, columns and sample values before writing the final SQL
2. Ground       → use the values actually stored ('CANCELED', not 'cancelled')
3. Verify       → run the draft query and check that the results make sense
4. Recover      → when a query errors or returns nothing, figure out why and fix it
5. Be efficient → stop exploring once it has what it needs
```

## Metrics

| Metric | What it shows | Target |
|---|---|---|
| **Execution accuracy on BIRD dev** | Main score: do the results match the correct ones? | Well above base Qwen3-4B; Native mini's 76.86% (BIRD test) is the stretch goal |
| Accuracy on databases held out of training | Whether it learned the behavior or memorized databases | Close to its overall accuracy |
| Average number of tool calls | Efficiency | Low, and falling over training |
| Rate of invalid SQL | Basic competence | Close to 0% |

## Shortcuts to guard against (reward hacking)

| Shortcut | Defense |
|---|---|
| Runs dozens of queries | Cap tool calls and add a small penalty for each call |
| Learns the training databases by heart | Keep some databases out of training entirely |
| Returns huge result sets so something matches | Grade with exact result-set match |
| Runs write queries | Read-only connection, every time |

## Order of work

Measure base Qwen3-4B on BIRD dev first. Every improvement after that is judged against that number.

## Acknowledgements

- **[SkyRL](https://github.com/NovaSky-AI/SkyRL)** (NovaSky-AI, Apache-2.0): the RL framework and the `text2sql` environment dbscout evaluates and trains in. The agent's system prompt (`src/dbscout/data/skyrl_system_prompt.txt`) is copied unchanged from SkyRL's dataset [NovaSky-AI/SkyRL-SQL-653-data-newfmt](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt). See [its source note](src/dbscout/data/skyrl_system_prompt.SOURCE.md).



&nbsp;