# dbscout

Given a database it has never seen and a question, return the correct answer in as few query calls as possible.

See [docs/implementation-plan.md](docs/implementation-plan.md) for the phased build plan.

## Results

Multi-turn RL (GRPO) took Qwen3-4B from 58.5% to 60.3% on BIRD dev, +1.83 points (standard error 0.82, paired by question). The same training repeated with a different seed scored 60.6%, so the gain repeats.

![BIRD dev: base Qwen3-4B 58.5%; RL on BIRD train only 58.3% (range 58.0–58.6% over 3 attempts); RL on BIRD train plus Spider 60.3% for the saved model, 60.6% for a repeat with another seed](docs/img/bird_dev_by_training_data.svg)

| BIRD dev | Questions | Base | Trained |
|---|---:|---:|---:|
| **Overall** | 1,534 | 58.5% | **60.3%** |
| Simple | 925 | 66.3% | 68.3% |
| Moderate | 464 | 49.6% | 49.8% |
| Challenging | 145 | 37.2% | 42.8% |

![The saved model's score on 10 databases never seen in training, by training step: 54.1% at step 0, 58.9% at step 70](docs/img/heldout_saved_model_by_step.svg)

- Training on BIRD train alone left BIRD dev flat: 58.0–58.6% over three attempts.
- Adding Spider's questions, from 135 more databases, raised it.
- The score on unseen databases was flat until step 20 and rose by step 50, so judging a run at step 20 or 30 misleads.

**Against published models** (BIRD dev, %):

| System | Base model | Untrained | Trained |
|---|---|---:|---:|
| **dbscout** | Qwen3-4B | 58.5 | **60.3** |
| MTIR-SQL | Qwen3-4B | 47.6 | 63.1 |
| SQL-R1-7B | Qwen2.5-Coder-7B | 58.2 | 63.7 |
| Reasoning-SQL-7B | Qwen2.5-Coder-7B | 58.73 | 64.01 |
| OmniSQL-7B | Qwen2.5-Coder-7B-Instruct | 50.9 | 63.9 |
| SQL-Trail-7B | Qwen2.5-Coder-7B-Instruct | 50.9 | 60.1 |

dbscout ends below all of them except SQL-Trail-7B, which it matches, and its gain (+1.8) is much smaller than theirs (+5 to +16). Prompts and decoding differ between papers (dbscout scores one sample at temperature 0.6), so the rows are not directly comparable. Sources: [docs/report.md, section 5](docs/report.md#5-how-it-compares-to-published-work).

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