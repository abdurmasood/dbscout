# dbscout

Qwen3-4B trained with multi-turn reinforcement learning (RL) to answer questions about databases it has never seen, by running SQL and reading the results.

By Abdur Rafey Masood ([github.com/abdurmasood](https://github.com/abdurmasood)).

## Results

Training took [BIRD](https://arxiv.org/abs/2305.03111) (Li et al., 2023) dev from 58.5% to 60.3% (+1.8 points). A second training run with the same recipe scored 60.6%, so the gain repeats (that model was not kept).

![BIRD dev questions answered right: untrained Qwen3-4B 58.5%, dbscout after training 60.3%](docs/img/bird_dev_before_after.svg)

What it learned ([how this was measured](docs/lab-log.md#behaviour-check-what-rl-changed-in-how-the-model-answers)):

- It now submits a query it already ran and saw rows from: 86% of answers, up from 76% (87% in the second training run). It almost never answers without running a query: 1% of questions, down from 11%.
- It did not get better at fixing SQL errors or at retrying after empty results.

Against published models:

![BIRD dev before and after training: dbscout 58.5 to 60.3; MTIR-SQL 47.6 to 63.1; SQL-R1-7B 58.2 to 63.7; Reasoning-SQL-7B 58.7 to 64.0; OmniSQL-7B 50.9 to 63.9; SQL-Trail-7B 50.9 to 60.1](docs/img/readme_vs_published.svg)

dbscout ends below all but SQL-Trail-7B and gains far less (+1.8 against +5 to +16), though prompts and decoding differ between papers ([sources](docs/report.md#5-comparison-with-published-work)).

## How it works

![How dbscout works: a question, its database schema and BIRD's hint, if any, go to Qwen3-4B, which thinks and writes a SQL query; a read-only database runs it with a 5 s limit and sends back the rows or the error, and this repeats up to 5 turns (6 in training) until the model gives its final SQL, graded on whether it returns the same rows as the correct SQL; in training only, each answer is scored (1 same rows, up to 0.5 near miss, 0 wrong rows or SQL error, −1 no final SQL) and, of 5 answers per question, those that scored above their group's average are made more likely (Group Relative Policy Optimization, GRPO)](docs/img/how_it_works.svg)

Training is multi-turn Group Relative Policy Optimization (GRPO) in SkyRL, on BIRD train plus [Spider](https://arxiv.org/abs/1809.08887) (Yu et al., 2018). More in [docs/report.md](docs/report.md#1-what-dbscout-is).

## Run it yourself

1. **Set up.** Installs the dependencies, downloads BIRD dev and the base Qwen3-4B (32 GB) and checks the grader. It does not test or train a model. Needs an Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and about 33 GB of free disk.
   ```sh
   git clone https://github.com/abdurmasood/dbscout && cd dbscout && just setup
   ```
2. **Test a model on BIRD dev.** Runs the base Qwen3-4B on the Mac and grades its answers; `--model` takes another model, such as the trained one, [published on Hugging Face](https://huggingface.co/abdurrafeymasood/dbscout) (17.6 GB, downloaded on its first run). On a Linux GPU it is faster: all 1,534 questions took 56 minutes on one RTX 4090 ([how](docs/setup.md#on-a-linux-gpu)).
   ```sh
   uv run dbscout eval --limit 2   # the first 2 questions
   uv run dbscout eval             # all 1,534
   uv run dbscout eval --model abdurrafeymasood/dbscout --limit 2   # the trained model
   ```
3. **Train.** Needs 8 H100 GPUs on one rented machine; the saved model's run took about 4.4 hours and cost $156. Command and inputs: [setup.md](docs/setup.md#train).

[Report](docs/report.md) · [Every run](docs/results.md) · [Full log](docs/lab-log.md) · [Setup details](docs/setup.md) · [Build plan](docs/implementation-plan.md)

## Credits

Built on [SkyRL](https://github.com/NovaSky-AI/SkyRL) (NovaSky-AI, Apache-2.0), the RL framework and `text2sql` environment dbscout trains and evaluates in. The system prompt is copied unchanged from SkyRL's dataset [NovaSky-AI/SkyRL-SQL-653-data-newfmt](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt) ([source note](src/dbscout/data/skyrl_system_prompt.SOURCE.md)).

## Cite

```bibtex
@misc{dbscout,
  title        = {dbscout},
  author       = {Abdur Rafey Masood},
  year         = {2026},
  howpublished = {\url{https://github.com/abdurmasood/dbscout}}
}
```

Licence: [Apache-2.0](LICENSE).
