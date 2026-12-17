# dbscout: multi-turn RL for text-to-SQL on Qwen3-4B

- **Result:** the saved model scores 60.3% on BIRD dev, against 58.5% for the untrained model: **+1.83 points (SE 0.82)**, paired by question. The same training with another seed scored 60.6%; averaged per question, the two seeds give +1.96 (SE 0.74).
- **What made the difference:** training on more databases (BIRD train plus Spider). Four earlier runs trained on BIRD train alone and stayed at 58.0–58.6%.
- **Against published work:** below the published trained 4B and 7B models, and the gain is much smaller than theirs (+2 against +5 to +16). The untrained start is much higher than in MTIR-SQL, the closest paper, which also uses Qwen3-4B.
- **Cost:** $130.82 and $155.83 of GPU for the two runs that worked, on 8× H100.

All dbscout numbers come from [results.md](results.md) and the held-out-database plan (`runs/heldout-db-plan-20261215/plan.md`, gitignored).

## 1. What dbscout is

Qwen3-4B (`Qwen/Qwen3-4B@1cfa9a72`) as an agent: for each question it can run SQL on the real database, read the rows that come back, and then give a final query. It is trained with multi-turn GRPO in SkyRL v0.3.0 and scored on BIRD dev: 1,534 questions on 11 databases. None of those databases is in BIRD train, so the score measures how the model does on databases it has never seen.

![How dbscout works: a question, its database schema and BIRD's hint, if any, go to Qwen3-4B, which thinks and writes a SQL query; a read-only database runs it with a 5 s limit and sends back the rows or the error, and this repeats up to 5 turns (6 in training) until the model gives its final SQL, graded on whether it returns the same rows as the correct SQL; in training only, each answer is scored (1 same rows, up to 0.5 near miss, 0 wrong rows or SQL error, −1 no final SQL) and, of 5 answers per question, those that scored above their group's average are made more likely (GRPO)](img/how_it_works.svg)

## 2. Setup

| | |
|---|---|
| Model | Qwen3-4B, full fine-tune from the pretrained weights (no LoRA) |
| Harness | SkyRL's text2sql environment (skyrl-gym 0.4.0) and system prompt, schema text from OmniSQL's BIRD files, BIRD's hints included. Each SQL result goes back as its own user message (`generator.use_conversation_multi_turn=true`) |
| Reward (gym v1, `src/dbscout/gym/`) | 1.0 for the same distinct rows as the correct SQL (row order ignored). 0 to 0.5 for a near miss: 0.5 × row F1 × share of matched columns. 0 for wrong rows, no rows or a SQL error. −1 for no `<solution>` or a broken one. Exploring queries are free |
| Training (both seeds) | 3,505 questions: 2,283 from 58 BIRD train databases + 1,222 from 135 Spider train databases. Both sets kept only questions where the untrained model's 5 samples scored differently. Batch 64, 5 samples per question, lr 1e-6, KL off, 6 turns, temperature 0.6, top-p 0.95, 3,000 tokens per turn, 70 steps (about 1.3 passes) |
| Mid-run check | 204 questions on 10 BIRD train databases held out of training, 5 samples each, every 10 steps |
| Eval | `dbscout eval` on vLLM, 5 turns, one sample at temperature 0.6, top-p 0.95. Correct if the final SQL returns the correct rows (SkyRL's grader, 30 s limit). One SE on BIRD dev is about 1.3 points unpaired, about 0.8 paired by question |
| Compute | One RunPod pod with 8× H100 SXM at $35.12/h per run; screens and baselines on RTX 4090s at $0.89/h |
| Cost | Seed 42 $130.82 (223.5 min), plus $8.04 of Spider screening. Seed 9 $155.83 (266.2 min, including about 29 min held while deciding whether to resume and a 47 min model copy). The four earlier trainings cost $239.81 together |

## 3. What did not work: four earlier trainings

![BIRD dev answer accuracy by training, against base Qwen3-4B at 58.5%: 359 SkyRL-SQL-653 questions with skyrl-gym's 1/0/−1 reward 58.4% (30 steps, $55.72); BIRD train, 8,318 questions 58.0% (30 steps, $60.72); the 2,487 screened BIRD train questions with gym v1's partial credit 58.2% (30 steps, $61.82); 650 of those repeated with 200 held back 58.6% (30 steps, $61.55); BIRD train plus Spider 60.6% with seed 42 (70 steps, $130.82) and 60.3% with seed 9, the saved model (70 steps, $155.83)](img/bird_dev_by_run.svg)

Cost is the drop in the RunPod balance. The last two were stopped at step 30 by a rule set in advance: the practice exact-answer rate had not risen by +2 points.

**Why they failed.** The last three trained only on BIRD train's databases, and BIRD dev's 11 databases are not among them. In the last one, the held-back questions rose **+4.50 points (SE 1.77)** while BIRD dev moved +0.1. The 200 held-back questions came from 59 databases that were all in training too, so the check rewarded getting better at known databases, which BIRD dev does not test.

## 4. What worked: more databases, checked on whole held-out databases

Two trainings changed one lever: training also on Spider (135 more databases). The mid-run check held out 10 whole BIRD train databases, so it asks the question BIRD dev asks. They differ only in the seed (`trainer.seed` 42 and 9), which changes the data order and the sampling. Only seed 9's model was kept.

![BIRD dev answer accuracy, base / seed 42 / seed 9 (saved): overall (1,534 questions) 58.5% / 60.6% / 60.3%; simple (925) 66.3% / 67.9% / 68.3%; moderate (464) 49.6% / 50.6% / 49.8%; challenging (145) 37.2% / 45.5% / 42.8%](img/bird_dev_by_difficulty.svg)

- Paired by question against the base model: seed 42 +2.09 (SE 0.85), 102 questions flipped wrong→right and 70 right→wrong; seed 9 +1.83 (SE 0.82), 93 and 65. Format OK: 97.8% base, 99.2% seed 42, 99.1% seed 9.
- The two seeds agree: seed 9 minus seed 42 is −0.26 (SE 0.77). Averaged per question, they give **+1.96 (SE 0.74)** over the base model, about 2.6 SE.
- Seed 42 cleared the 60.5% bar set in advance by 0.1 point; seed 9 is 0.2 under it.
- By difficulty, challenging questions moved most (+8.3 and +5.6 points, on 145 questions). Moderate questions barely moved.

![Held-out-databases score by training step: seed 42 from 52.1% at step 0 to 58.7% at step 70, seed 9 (saved) from 54.1% to 58.9%](img/heldout_by_step.svg)

![Held-out databases, change against step 0 paired by question (SE): seed 42 +5.98 (1.41) at step 20, +4.51 (1.49) at 30, +5.69 (1.46) at 50, +6.67 (1.50) at 70; seed 9 (saved) +0.39 (1.71), +1.96 (1.67), +4.61 (1.69), +4.80 (1.64)](img/heldout_gain_by_step.svg)

This is the first check that moved together with BIRD dev. With seed 9 the gain came later, between steps 30 and 50.

**A caveat on the size of the gain.** With no training, a majority vote over 5 answers per question also gives 60.6% on BIRD dev (+2.15, SE 0.62; [lab-log.md, "P2 cheap checks"](lab-log.md#p2-cheap-checks-raising-bird-dev-without-training-majority-vote-greedy-a-prompt-line-smarter-picking)). One trained sample matches five untrained ones. Greedy decoding of the untrained model gives 58.0%.

## 5. How it compares to published work

![BIRD dev execution accuracy, untrained to trained: dbscout (1 sample, T 0.6) 58.5 to 60.3, other seed 60.6; MTIR-SQL greedy 47.6 to 63.1 (64.4 in Table 1); SQL-R1-7B greedy 58.2 to 63.7, vote of 8 66.6; Reasoning-SQL-7B 58.73 to 64.01; OmniSQL-7B greedy 50.9 to 63.9, vote of 8 61.3 to 66.1; SQL-Trail-7B greedy 50.9 to 60.1, vote of 8 61.3 to 64.2; SQL-Trail-3B greedy 45.2 to 50.1, vote of 8 50.5 to 55.1](img/report_vs_published.svg)

Each row's start and end come from the same table in the same paper, so each pair shares a prompt and a decoding setup. Rows are not directly comparable with each other.

| System | Base model | Training data | Decoding | Source |
|---|---|---|---|---|
| **dbscout** | Qwen3-4B | BIRD train + Spider, 3,505 q | 1 sample, T 0.6 | results.md |
| MTIR-SQL | Qwen3-4B | BIRD and Spider | greedy (T 0) | arXiv 2510.25510, Tables 1, 4 |
| SQL-R1-7B | Qwen2.5-Coder-7B | SynSQL-2.5M samples (SFT, then RL) | greedy / vote of 8 | arXiv 2504.08600v5, Table 8 |
| Reasoning-SQL-7B | Qwen2.5-Coder-7B | BIRD train | Gemini-1.5-Pro schema linking; decoding not stated | arXiv 2503.23157v2, Table 2 |
| OmniSQL-7B | Qwen2.5-Coder-7B-Instruct | SynSQL-2.5M + BIRD + Spider (SFT only) | greedy / vote of 8 | arXiv 2503.02240v2, Table 4 |
| SQL-Trail-7B | Qwen2.5-Coder-7B-Instruct | SynSQL 0.8k + Spider 1k, no BIRD (SFT, then RL) | greedy / vote of 8 | arXiv 2601.17699, Table 1 |
| SQL-Trail-3B | Qwen2.5-Coder-3B-Instruct | same | greedy / vote of 8 | same, Table 1 |

- **dbscout is below every trained 4B and 7B number here except SQL-Trail-7B's greedy 60.1, which it matches.** It is 2.5–2.8 points under MTIR-SQL's 63.1 on the same base model, and 3.8–4.1 under its 64.4.
- **The gain is the weak part.** dbscout adds about 2 points; the others add about 5 to 16 on their own baselines. MTIR-SQL adds 15.5 on Qwen3-4B with a recipe close to dbscout's (GRPO, batch 64, 5 samples, lr 1e-6, T 0.6, 6 turns, KL removed).
- **The starting points differ by harness, not only by model.** Untrained Qwen3-4B scores 58.0% greedy in dbscout's harness and 47.6% in MTIR-SQL's (Table 4, untrained with tool use). MTIR-SQL uses CodeS and SQL-R1 database prompts with values and metadata; dbscout uses SkyRL's prompt and OmniSQL's schema text. Part of MTIR-SQL's larger gain may be fixing a prompt that starts lower; the papers do not let us separate the two.
- MTIR-SQL reports 64.4 (Table 1) and 63.1 for its GRPO-Filter run (Table 4) without saying what differs. SQL-R1's text gives 63.1 for its 7B model, while its Tables 1 and 8 give 66.6 (vote of 8) and Table 8 gives 63.7 greedy; the table values are used here.
- Not compared: the BIRD leaderboard (not checked), and BIRD test, which dbscout has not been scored on.

## 6. Engineering lessons

- **Check the format rule against the base model first.** With every turn in one assistant message, the untrained model scored 5.2% under SkyRL's format check while answering 56.4% right; one message per SQL result fixed it (58.0%).
- **A reward can teach the model to stop exploring.** In an early training with every turn in one assistant message, the share of Spider dev answers that ran a query fell from 76.9% to 1.9% in 30 steps, because a missing `<think>` after a result scored −1.
- **Screen the training questions with the base model before paying for training.** In the BIRD-train-only training ($60.72), 74.8% of GRPO groups had all 5 samples tied, so each step learned from 8–22 of 64 prompts. The BIRD screen ($20.23) kept the 29.9% that do not tie.
- **Pilot a screen before the full screen.** The Spider pilot ($0.98, 400 questions) predicted 20.0% kept (95% CI 16.2–23.8%); the full screen ($7.06) kept 18.5%.
- **Hold out whole databases, not questions.** In the repeated-questions training, held-back questions rose +4.5 on training databases while BIRD dev stayed flat.
- **Do not stop on an early, noisy look.** The round-20/30 rule would have killed the seed 9 training (held-out gain +0.39 at step 20, +1.96 at step 30), which reached +4.80 on held-out databases and 60.3% on BIRD dev.
- **Expect about 2 points of eval noise.** The same untrained model scored 52.1% and 54.1% on the held-out databases under two seeds.
- **Keep the model export.** The four earlier trainings and seed 42 did not keep theirs. Seed 9 kept both exports, SHA-256-checked; each 17.6 GB copy took about 47 min at the Mac's 6 MB/s, and about $21 of pod time was spent only waiting for the copy.
- **Pair comparisons by question.** On BIRD dev, one SE is about 1.3 points unpaired and about 0.8 paired, which is what makes a 2-point gain measurable.

## 7. Limits

- **Two seeds.** The gain is +1.83 and +2.09, about 2.6 SE together. A third seed would narrow it.
- **One benchmark.** Only BIRD dev was scored; not BIRD test, Spider test, or Spider-DK, -Syn and -Realistic.
- **The seed 9 training was not one unbroken run.** It stopped at steps 20 and 30 and resumed from checkpoints, and vLLM's sampling restarted each time.
- **Different decoding from most papers.** dbscout scores one sample at temperature 0.6; most published numbers are greedy or a vote of 8.
- **No training compute comparison.** The papers report GPUs (8× A100 for MTIR-SQL, 8× 80 GB GPUs for SQL-R1) but not run times in the sections read here.
