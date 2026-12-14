"""dbscout's own training gym: a text-to-SQL reward environment for SkyRL.

It keeps skyrl-gym's text2sql episode (tags, observations, time limits, real
database files) and changes the reward: near misses earn partial credit, exploring
is never punished, and a missing <think> after an observation no longer fails the
answer. docs/gym-v1.md has the score table and the reasons.

Only skyrl_entrypoint imports SkyRL's trainer; it runs on the pod alone.
"""
