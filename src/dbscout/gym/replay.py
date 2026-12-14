"""Replays a recorded episode through the gym, to rescore it without a model.

dbscout eval records each episode's transcript: the model's turns and skyrl-gym's
observations, joined. Splitting it back and feeding the turns to DbscoutSqlEnv
runs every exploration query again and scores the answer with the gym's rules. The
replayed observations must equal the recorded ones; that checks that the gym shows
the model exactly what skyrl-gym showed it.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dbscout.gym.env import DbscoutSqlEnv, EpisodeScore
from dbscout.gym.settings import GymSettings

# skyrl-gym's observation (tools/sql.py): the reminder always closes it. No other
# <observation> inside, so a partial copy in the model's text never starts a match.
_OBSERVATION = re.compile(
    r"\n\n<observation>(?:(?!<observation>).)*?\n<reminder>You have \d+ turns left "
    r"to complete the task\.</reminder></observation>\n\n",
    re.DOTALL,
)
_INVALID_ACTION = "\n\n<observation>Your previous action is invalid."
_TIMEOUT = "\n\n<observation>SQL Timeout:"
# SQL error observations name the database file, whose folder differs per machine.
_DB_FILE = re.compile(r", db file: [^\n]*?\.sqlite\n")
# skyrl-gym's prefix when it shows only the first 50 rows (tools/sql.py).
_TRUNCATED = "<observation>Truncated to 50 lines"


@dataclass(frozen=True)
class Replay:
    """A rescored episode.

    Attributes:
        result: The gym's score for it.
        observations_match: Every replayed observation shows the same lines as
            the recorded one, in any order (see same_observation).
        recorded_timeouts: Queries the recording shows stopped at the 5 s limit.
            The replay's own count depends on this machine's speed.
    """

    result: EpisodeScore
    observations_match: bool
    recorded_timeouts: int


def split_transcript(transcript: str) -> tuple[list[str], list[str]]:
    """Splits a transcript into the model's turns and the observations between them.

    The model sometimes quotes an earlier observation, reminder and all, in a later
    turn. Generation stops at </sql>, so </sql> only ever ends a turn: a real
    observation follows </sql>, or is skyrl-gym's hint for a turn without SQL.

    Returns:
        n turns and n - 1 observations.
    """
    turns, observations, start = [], [], 0
    for match in _OBSERVATION.finditer(transcript):
        follows_sql = transcript.endswith("</sql>", start, match.start())
        if not (follows_sql or match.group().startswith(_INVALID_ACTION)):
            continue
        turns.append(transcript[start : match.start()])
        observations.append(match.group())
        start = match.end()
    turns.append(transcript[start:])
    return turns, observations


def replay(transcript: str, extras: Mapping[str, Any], settings: GymSettings) -> Replay:
    """Feeds a recorded episode's turns to the gym and scores it.

    Args:
        transcript: The recorded turns and observations.
        extras: The row as SkyRL would pass it, with the run's max_turns.
        settings: Database root and waste penalty.

    Returns:
        The score and whether the observations matched.

    Raises:
        ValueError: If the episode does not end at its last recorded turn.
    """
    turns, recorded = split_transcript(transcript)
    env = DbscoutSqlEnv(settings, extras)
    replayed = []
    for number, turn in enumerate(turns, start=1):
        output = env.step(turn)
        replayed += [message["content"] for message in output["observations"]]
        if output["done"] != (number == len(turns)):
            raise ValueError(f"episode ends at turn {number} of {len(turns)}")
    assert env.result is not None  # the last step was done
    same = len(replayed) == len(recorded) and all(
        same_observation(ours, theirs)
        for ours, theirs in zip(replayed, recorded, strict=True)
    )
    timeouts = sum(text.startswith(_TIMEOUT) for text in recorded)
    return Replay(env.result, same, timeouts)


def same_observation(replayed: str, recorded: str) -> bool:
    """Whether two observations of one query show the same thing.

    skyrl-gym lists the distinct rows in Python's set order, which differs between
    interpreters (hash(None) is per-process before Python 3.12), so lines are
    compared in any order. When it shows only the first 50 rows, which 50 also
    depends on that order, so only the truncation itself is compared.
    """
    replayed, recorded = _DB_FILE.sub("\n", replayed), _DB_FILE.sub("\n", recorded)
    if recorded.lstrip().startswith(_TRUNCATED):
        return replayed.lstrip().startswith(_TRUNCATED)
    return sorted(replayed.splitlines()) == sorted(recorded.splitlines())
