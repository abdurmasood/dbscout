"""Counts wasted exploration queries and, when switched on, charges for them.

A query is wasted when it repeats an earlier query of the same episode (same text,
ignoring whitespace) or is stopped at the 5 s limit. The first run of any query
that finishes is always free, so exploring itself never costs anything.

The penalty is off by default (0.0). When on, it lowers only scores above 0, and
never below 0: a wrong answer scores 0 with or without wasted queries, -1 is never
touched, and the total is capped so an exact answer always beats every near miss.
"""

from dataclasses import dataclass, field

MAX_WASTE_PENALTY = 0.05  # per wasted query
# 1.0 - 0.25 = 0.75 keeps an exact answer above the best near miss (0.5).
MAX_TOTAL_WASTE_PENALTY = 0.25


def check_waste_penalty(per_query: float) -> float:
    """Returns per_query if it is a valid waste penalty.

    Raises:
        ValueError: If it is negative or above MAX_WASTE_PENALTY.
    """
    if not 0.0 <= per_query <= MAX_WASTE_PENALTY:
        raise ValueError(
            f"waste penalty must be between 0 and {MAX_WASTE_PENALTY}, got {per_query}"
        )
    return per_query


@dataclass
class WasteLog:
    """The exploration queries of one episode.

    Attributes:
        queries: Queries the environment ran.
        repeats: Of those, how many repeated an earlier one.
        timeouts: Of those, how many were stopped at the time limit.
        wasted: Repeated or timed out; a repeat that also timed out counts once.
    """

    queries: int = 0
    repeats: int = 0
    timeouts: int = 0
    wasted: int = 0
    _seen: set[str] = field(default_factory=set, repr=False)

    def record(self, sql: str, timed_out: bool) -> None:
        """Adds one query the environment ran."""
        key = " ".join(sql.split())
        repeated = key in self._seen
        self._seen.add(key)
        self.queries += 1
        self.repeats += repeated
        self.timeouts += timed_out
        self.wasted += repeated or timed_out


def apply_waste_penalty(score: float, wasted: int, per_query: float) -> float:
    """Lowers a positive score by per_query for each wasted query, down to 0 at most.

    Args:
        score: The answer's score before the penalty.
        wasted: Wasted queries in the episode.
        per_query: The penalty per wasted query; 0.0 switches it off.

    Returns:
        The score after the penalty.
    """
    if score <= 0.0:
        return score
    penalty = min(wasted * check_waste_penalty(per_query), MAX_TOTAL_WASTE_PENALTY)
    return max(score - penalty, 0.0)
