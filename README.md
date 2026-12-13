# dbscout

Given a database it has never seen and a question, return the correct answer in as few query calls as possible.

See [docs/implementation-plan.md](docs/implementation-plan.md) for the phased build plan.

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