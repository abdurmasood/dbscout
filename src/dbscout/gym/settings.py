"""The gym's settings, and how they are given on the training command line.

SkyRL's config is strict: it rejects keys it does not define. So the gym's own
settings use a dbscout. prefix and are split off before SkyRL parses the rest:

    scripts/train/qwen3_4b_small.sh dbscout.waste_penalty=0.05
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dbscout.gym.waste import check_waste_penalty

OVERRIDE_PREFIX = "dbscout."


@dataclass(frozen=True)
class GymSettings:
    """Settings shared by every episode.

    Attributes:
        db_path: The database root in SkyRL's layout, e.g. holding
            spider/database/<db_id>/<db_id>.sqlite; SkyRL's text2sql db_path.
        waste_penalty: Charge per wasted query (waste.py); 0.0, the default, is off.
    """

    db_path: str
    waste_penalty: float = 0.0

    def __post_init__(self) -> None:
        check_waste_penalty(self.waste_penalty)


def split_overrides(args: Sequence[str]) -> tuple[dict[str, float], list[str]]:
    """Separates the gym's dbscout.* overrides from SkyRL's.

    Args:
        args: Command-line overrides, each key=value.

    Returns:
        The gym's settings by name, and the arguments left for SkyRL, in order.

    Raises:
        ValueError: If a dbscout.* key is unknown or its value is not a number.
    """
    gym: dict[str, float] = {}
    skyrl: list[str] = []
    for arg in args:
        if not arg.startswith(OVERRIDE_PREFIX):
            skyrl.append(arg)
            continue
        key, _, value = arg[len(OVERRIDE_PREFIX) :].partition("=")
        if key != "waste_penalty":
            raise ValueError(f"unknown gym setting {arg!r}; known: waste_penalty")
        gym[key] = float(value)
    return gym, skyrl
