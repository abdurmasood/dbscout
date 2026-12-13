# Results

## P0 baseline: base Qwen3-4B on BIRD dev

_Run 2026-12-14 on RunPod: one RTX 4090, vLLM 0.35.0, 32 questions in flight, 40 min for all 1,534 questions. Commit `12b2aa5`, model `Qwen/Qwen3-4B@1cfa9a72`._

Harness: SkyRL's text2sql environment (skyrl-gym 0.4.0), SkyRL's system prompt, 5 turns, temperature 0.6, top-p 0.95, top-k off, 3,000 tokens per turn. Same harness and sampling as the Mac (MLX) run, which was stopped after 17 questions.

| Split | Questions | SkyRL correct | SkyRL mean score | Answer correct | Format OK | Avg tool calls | Invalid SQL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Overall** | 1,534 | **5.2%** | −0.842 | **56.4%** | 10.6% | 1.39 | 8.4% |
| Simple | 925 | 5.1% | −0.870 | 65.1% | 7.9% | 1.37 | 5.7% |
| Moderate | 464 | 5.0% | −0.817 | 44.6% | 13.4% | 1.39 | 13.3% |
| Challenging | 145 | 6.9% | −0.745 | 38.6% | 18.6% | 1.52 | 9.5% |

- **SkyRL correct**: the share of questions that score 1.0 (right answer and right format). The best possible score is 99.87%: two questions' correct SQL runs past SkyRL's 30 s grading limit.
- **Answer correct**: the final SQL returns the correct results, whatever the format.
- **Invalid SQL**: SQL calls that errored or timed out, out of all SQL calls.

Scores: 80 questions scored 1.0, 82 scored 0.0 and 1,372 scored −1.0 (bad format).

### Why the format check fails

Of the 1,372 transcripts that fail SkyRL's format check, 1,335 have the same cause: after a SQL result (`</observation>`), the model goes on without opening a new `<think>` block. It usually writes a stray `</think>` and then its answer. SkyRL requires every turn after an observation to start with `<think>`. The other 37 transcripts never give a `<solution>`.

The base model gets the answer right 56.4% of the time but scores only 5.2%, because SkyRL's score counts both answer and format. The first thing RL has to teach is this turn format.

### Mac (MLX) and GPU (vLLM) on the same questions

The Mac run used the same commit's harness and settings but stopped after 17 questions. Sampling is random in both runs, so individual questions can differ.

| Questions | Run | Answer correct | Format OK | SkyRL 1.0 | Tool calls |
|---|---|---:|---:|---:|---:|
| First 7 | Mac | 4 | 1 | 0 | 6 |
| First 7 | GPU | 4 | 0 | 0 | 11 |
| First 17 | Mac | 8 | 4 | 1 | 14 |
| First 17 | GPU | 8 | 3 | 1 | 19 |

### Differences from the Mac harness

| | Mac run | GPU run |
|---|---|---|
| Engine | MLX (mlx-lm 0.32.2, mlx 0.32.5), one question at a time | vLLM 0.35.0 on an RTX 4090, 32 questions in flight |
| transformers (renders the chat template) | 5.27.1 | 5.25.1, the latest vLLM allows |
| numpy (pandas renders SQL results with it) | 2.4.6 | 2.3.5, the latest vLLM allows |
| Python, SQLite, skyrl-gym, pandas | 3.11.14, 3.50.4, 0.4.0, 3.1.2 | same |
| top-k | off (MLX's default) | off, sent with every request; vLLM would otherwise take 20 from Qwen3's `generation_config.json` |
| Record order in `episodes.jsonl` | question order | the order questions finished |

SkyRL's SQL time limits (5 s per tool call, 30 s for grading) measure wall-clock time, so running 32 questions at once could push a slow query over the limit. That happened rarely: 5 of the 1,534 transcripts contain a SQL timeout.
