"""A run's folder: its manifest and one JSON line per finished question.

Each record is flushed and fsynced as soon as it's written, so an interrupted run
loses at most the question in progress and can be resumed.
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_MANIFEST = "manifest.json"
_EPISODES = "episodes.jsonl"


class RunMismatchError(RuntimeError):
    """A run folder already holds a run with different settings."""


class RunDir:
    """Creates or resumes a run folder."""

    def __init__(self, path: Path, config: dict[str, Any]) -> None:
        """Opens path, writing a manifest the first time.

        Args:
            path: The run folder; created if missing.
            config: Everything that defines the run (code, model, data, settings).

        Raises:
            RunMismatchError: If path holds a run whose config differs.
        """
        path.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._episodes = path / _EPISODES
        manifest_path = path / _MANIFEST
        if manifest_path.exists():
            _check_same_config(json.loads(manifest_path.read_text())["config"], config)
        else:
            manifest = {"config": config, "created_at": datetime.now(UTC).isoformat()}
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    def load_records(self) -> list[dict[str, Any]]:
        """Returns finished records, dropping a partly written last line."""
        if not self._episodes.exists():
            return []
        lines = self._episodes.read_text().splitlines()
        records = []
        for index, line in enumerate(lines):
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise
                # An interrupted write left half a line; remove it so appends stay valid.
                self._episodes.write_text("".join(f"{kept}\n" for kept in lines[:-1]))
        return records

    def append(self, record: dict[str, Any]) -> None:
        """Writes one record and forces it to disk."""
        with self._episodes.open("a") as file:
            file.write(json.dumps(record) + "\n")
            file.flush()
            os.fsync(file.fileno())


def _check_same_config(existing: dict[str, Any], requested: dict[str, Any]) -> None:
    changed = sorted(
        key
        for key in existing.keys() | requested.keys()
        if existing.get(key) != requested.get(key)
    )
    if changed:
        raise RunMismatchError(f"run settings changed: {', '.join(changed)}")
