# Source of `skyrl_system_prompt.txt`

`skyrl_system_prompt.txt` is the system prompt from SkyRL's text-to-SQL training data, copied byte for byte. It is used unchanged so the agent is evaluated on the same prompt format SkyRL trains on.

- **Source dataset:** [NovaSky-AI/SkyRL-SQL-653-data-newfmt](https://huggingface.co/datasets/NovaSky-AI/SkyRL-SQL-653-data-newfmt). The text appears as the `system` message of every row in `train.parquet` and `validation.parquet`.
- **Project:** [SkyRL](https://github.com/NovaSky-AI/SkyRL) by NovaSky-AI (UC Berkeley Sky Computing Lab), licensed Apache-2.0.
- **Note:** the dataset itself had no license card when this file was copied (December 2026).

The file is kept byte-identical on purpose: its typos and unfilled `{db_details}`-style placeholders are part of the trained format. Don't edit it.
