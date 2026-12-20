# Results

TL;DR

- Base Qwen3-4B answers 58.5% of BIRD dev. The saved model answers 60.3%: +1.83 points (SE 0.82, the standard error). The same training with another seed gave 60.6%.
- What changed in the two trainings that worked: more databases (screened Spider questions from 135 databases added to BIRD train's 58; 650 to 3,505 questions) and longer training (70 steps instead of 30). These runs do not show which change mattered.
- What did not work: changing the training questions three times (once with a partial-credit reward), then repeating questions. Those four runs left BIRD dev at 58.0% to 58.6%.
- With no training, a majority vote over 5 base-model answers also gives 60.6% (+2.15, SE 0.62), at 5 times the compute.

![BIRD dev answer accuracy by training run, against base Qwen3-4B at 58.5%: 359 SkyRL-SQL-653 questions 58.4%; BIRD train, 8,318 questions 58.0%; 2,487 screened BIRD train questions with partial credit 58.2%; 650 of those repeated 58.6%; BIRD train plus Spider 60.6% for the second training run and 60.3% for dbscout](img/bird_dev_by_run.svg)

The chart shows the six training runs; screens, checks and baselines are below.

## What RL changed

RL changed one thing: the model now runs a query and submits a query that returned rows. Base model against the saved model: that share of final answers rose from 75.9% to 86.2%. Final answers that were never run fell from 22.1% to 10.3%, and questions with no query from 10.9% to 1.1%. Accuracy within each kind of answer did not move (63.5% and 63.8% when the final query had returned rows), so the gain comes from more answers of the better kind. [Full record](lab-log.md#behaviour-check-what-rl-changed-in-how-the-model-answers)

## Every run and check, newest first

### BIRD plus Spider, seed 9 (saved model): 60.3%

- Changed: only the seed (9, not 42).
- Result: 60.3%, +1.83 over the base model (SE 0.82) and −0.26 against seed 42 (SE 0.77). Both seeds averaged: +1.96 (SE 0.74). $155.83.
- Decided: the gain repeats. The stop rule set in advance would have ended this run at step 20, when the held-out databases had gained only 0.39 points. The gain came between steps 30 and 50, so those early checks are too noisy to judge a run.
- [Full record](lab-log.md#p2-ninth-launch-run-8b-again-with-a-new-seed-run-9-bird-dev-603)

### BIRD plus Spider, seed 42: 60.6%

- Changed: more databases. 2,283 BIRD train and 1,222 screened Spider questions, 70 steps, checked on 10 held-out BIRD databases.
- Result: 60.6%, +2.09 over the base model (SE 0.85), 0.1 point over the 60.5% bar set in advance. Accuracy on the held-out databases rose 6.67 points. $130.82.
- Decided: the first run where the held-out check and BIRD dev moved together. Repeat it with another seed.
- [Full record](lab-log.md#p2-eighth-launch-option-b-qwen3-4b-on-bird-plus-spider-checked-on-held-out-databases-bird-dev-606)

### Spider screen, the other 6,157 train questions: 1,142 kept

- Changed: the base model answered every Spider train question the pilot did not, 5 times each.
- Result: 1,142 kept (18.5%), the questions whose 5 answers score differently. $7.06.
- Decided: with the pilot's 80, these joined BIRD train.
- [Full record](lab-log.md#p2-spider-full-screen-base-qwen3-4b-on-the-other-6157-spider-train-questions-5-samples-each)

### Spider pilot screen, 400 questions: 80 kept

- Changed: a first look at Spider train. 400 questions, 5 answers each.
- Result: 80 kept (20.0%). Rescoring the answers found no mismatches. $0.98.
- Decided: screen the rest, projected at about $7 to $8.
- [Full record](lab-log.md#p2-spider-pilot-screen-base-qwen3-4b-on-400-spider-train-questions-5-samples-each)

### Gains without training: majority vote 60.6%

- Changed: no training. Majority vote, always taking the most likely token, an extra prompt line, and smarter picking among 5 answers.
- Result: a vote over 5 answers gives 60.6% (+2.15, SE 0.62). Always taking the most likely token gives 58.0% and the prompt line 58.3%. Smarter picking adds +0.52 over the vote (SE 0.24), under its +1 point bar.
- Decided: voting is built in as `dbscout eval --attempts 5`, off by default. It costs 5 times the generation.
- [Full record](lab-log.md#p2-cheap-checks-raising-bird-dev-without-training-majority-vote-greedy-a-prompt-line-smarter-picking)

### 650 BIRD questions repeated: 58.6%

- Changed: repetition. 650 screened questions, about 8 passes planned, 200 others held back.
- Result: accuracy on the training questions stayed flat (+1.34, SE 2.23), so training stopped at step 30. The held-back questions rose +4.50 (SE 1.77), but BIRD dev was 58.6%. $61.55.
- Decided: training stopped here, because three data changes and repetition had all left BIRD dev within noise of the base model. The next training run tried one new lever, more databases.
- [Full record](lab-log.md#p2-seventh-launch-qwen3-4b-repeating-650-learnable-bird-questions-stopped-at-step-30)

### Screened BIRD questions with partial credit: 58.2%

- Changed: a reward with [partial credit](gym-v1.md), and only the 2,487 screened questions.
- Result: 58.2%. Groups (one question's 5 answers) where all 5 scored the same fell to 33.0%, from 74.8% in the BIRD train run, but accuracy on the training questions did not rise (−1.16 points), so training stopped at step 30. $61.82.
- Decided: more signal per step did not help. Next, test repetition.
- [Full record](lab-log.md#p2-sixth-launch-qwen3-4b-after-30-grpo-steps-with-gym-v1-on-the-learnable-bird-questions)

### BIRD train screen: 2,487 of 8,318 kept

- Changed: the base model answered all 8,318 BIRD train questions, 5 times each.
- Result: 2,487 kept (29.9%), the questions whose 5 answers score differently. $20.23.
- Decided: train only on these 2,487.
- [Full record](lab-log.md#p2-question-screen-base-qwen3-4b-on-all-of-bird-train-5-samples-each)

### BIRD train, 8,318 questions: 58.0%

- Changed: BIRD train instead of SkyRL-SQL-653. 30 steps.
- Result: 58.0%. In 74.8% of groups, all 5 answers scored the same, so each step learned from 8 to 22 questions. $60.72.
- Decided: screen the questions first and give partial credit.
- [Full record](lab-log.md#p2-fifth-launch-qwen3-4b-after-30-grpo-steps-on-bird-train)

### SkyRL-SQL-653, conversation layout: 58.4%

- Changed: trained from the base model on 359 questions of SkyRL-SQL-653, the training set SkyRL-SQL used, with each SQL result in its own message. 30 steps.
- Result: 58.4%. The model kept querying (97.9% of questions, base model 89.4%), but its SQL did not get better. $55.72.
- Decided: the same recipe on BIRD train.
- [Full record](lab-log.md#p2-fourth-launch-qwen3-4b-after-30-grpo-steps-in-the-conversation-layout)

### Base model, conversation layout: 58.5%

- Changed: each SQL result goes back to the model as its own user message, as SkyRL, the training framework, does.
- Result: 58.5% answer correct. SkyRL's score, which also needs the right format, is 58.0%. About $1.75.
- Decided: 58.5% is the score every run is compared with.
- [Full record](lab-log.md#p0-baseline-conversation-layout-base-qwen3-4b-on-bird-dev)

### Base model, single-message layout: 56.4%

- Changed: the first baseline, with every turn and SQL result in one assistant message.
- Result: 56.4% answer correct, but SkyRL's score is 5.2%. 1,372 of 1,534 answers failed the format check, nearly all because the model did not open a new `<think>` reasoning block after a SQL result.
- Decided: the layout caused it, not the model. Replaced by the conversation layout.
- [Full record](lab-log.md#p0-baseline-single-message-layout-base-qwen3-4b-on-bird-dev)
