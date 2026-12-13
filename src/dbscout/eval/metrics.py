"""Summary numbers for a run, overall and by difficulty."""

from collections import defaultdict
from typing import Any


def summarize(records: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Summarizes records overall and per difficulty label.

    Returns:
        {"overall": stats, "<difficulty>": stats, ...}. Each stats dict holds:
        questions; skyrl_correct (share scoring 1.0); skyrl_mean_score;
        answer_correct and format_ok (shares); avg_tool_calls; invalid_sql_rate
        (SQL calls that returned an error or timed out, over all SQL calls).
    """
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        groups[record.get("difficulty") or "unknown"].append(record)
    return {"overall": _stats(records)} | {
        name: _stats(group) for name, group in sorted(groups.items())
    }


def _stats(records: list[dict[str, Any]]) -> dict[str, float]:
    count = len(records)
    tool_calls = sum(r["tool_calls"] for r in records)
    return {
        "questions": count,
        "skyrl_correct": sum(r["reward"] == 1.0 for r in records) / count,
        "skyrl_mean_score": sum(r["reward"] for r in records) / count,
        "answer_correct": sum(r["answer_correct"] for r in records) / count,
        "format_ok": sum(r["format_ok"] for r in records) / count,
        "avg_tool_calls": tool_calls / count,
        "invalid_sql_rate": (
            sum(r["sql_errors"] for r in records) / tool_calls if tool_calls else 0.0
        ),
    }


def format_summary(summary: dict[str, dict[str, float]]) -> str:
    """Formats a summary as one line per group, for logs and messages."""
    return "\n".join(
        f"{name}: n={stats['questions']}"
        f" | SkyRL correct {stats['skyrl_correct']:.1%}"
        f" (mean score {stats['skyrl_mean_score']:+.3f})"
        f" | answer correct {stats['answer_correct']:.1%}"
        f" | format OK {stats['format_ok']:.1%}"
        f" | avg tool calls {stats['avg_tool_calls']:.2f}"
        f" | invalid SQL {stats['invalid_sql_rate']:.1%}"
        for name, stats in summary.items()
    )
