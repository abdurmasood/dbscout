"""Draw the README's two results charts as SVGs in docs/img/.

Every number comes from docs/results.md; edit the constants below when a new run lands
there, then rerun:

    uv run --with matplotlib python scripts/plot_readme_charts.py

matplotlib is not a dbscout dependency; `uv run --with` brings it in for this run only.
"""

from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "img"

# BIRD dev questions answered right, out of 1,534. results.md gives percentages to one
# decimal plus each run's flips against the base model (wrong->right, right->wrong), and
# only these counts fit both: base 897 (58.5%); BIRD train only, runs 5-7: 897-7, 897-4,
# 897+2; BIRD train + Spider, runs 8b and 9: 897+32, 897+28. Counts, not rounded
# percentages, so the averages are exact.
BIRD_DEV_QUESTIONS = 1534
BASE_CORRECT = 897
BIRD_TRAIN_ONLY_CORRECT = [890, 893, 899]
BIRD_PLUS_SPIDER_CORRECT = [929, 925]

# Held-out databases (%), 204 questions x 5 samples, after each training step.
# results.md, runs 8b and 9 (same recipe, seeds 42 and 9); the chart shows their mean.
HELDOUT_BY_STEP = {
    0: (52.1, 54.1),
    10: (54.6, 53.3),
    20: (58.0, 54.5),
    30: (56.6, 56.1),
    40: (56.5, 57.2),
    50: (57.7, 58.7),
    60: (57.6, 59.2),
    70: (58.7, 58.9),
}

# One SVG must read on GitHub's light (#ffffff) and dark (#0d1117) pages: transparent
# background, mid-grey ink and a blue that keeps 3:1 contrast on both.
INK = "#8a8a8a"
ACCENT = "#2f85e6"
FONT_SIZE = 11


def percent(correct: float) -> float:
    """Share of BIRD dev answered right, in percent."""
    return 100 * correct / BIRD_DEV_QUESTIONS


def style_axes(axes: plt.Axes) -> None:
    """Grey text and spines, no top/right box."""
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(INK)
    axes.tick_params(colors=INK, labelsize=FONT_SIZE)
    axes.xaxis.label.set_color(INK)
    axes.yaxis.label.set_color(INK)


def plot_bird_dev_by_training_data(path: Path) -> None:
    """One dot per training setup (the mean of its runs), a whisker for their range."""
    rows = [
        ("Base Qwen3-4B, untrained", [BASE_CORRECT], INK),
        ("RL on BIRD train only\n(3 attempts)", BIRD_TRAIN_ONLY_CORRECT, INK),
        ("RL on BIRD train + Spider\n(2 seeds)", BIRD_PLUS_SPIDER_CORRECT, ACCENT),
    ][::-1]
    figure, axes = plt.subplots(figsize=(7.2, 2.4))
    axes.axvline(percent(BASE_CORRECT), color=INK, linestyle="--", linewidth=1)
    for row, (_, counts, color) in enumerate(rows):
        low, high = percent(min(counts)), percent(max(counts))
        average = percent(mean(counts))
        if len(counts) > 1:
            axes.plot([low, high], [row, row], color=color, linewidth=2)
            for end in (low, high):
                axes.plot([end, end], [row - 0.12, row + 0.12], color=color, lw=2)
        axes.scatter([average], [row], color=color, s=70, zorder=3)
        label = f"{average:.1f}%"
        if len(counts) > 1:
            label += f"  (range {low:.1f}–{high:.1f})"  # the whisker's ends
        axes.text(high + 0.12, row, label, color=INK, fontsize=FONT_SIZE, va="center")

    axes.set_yticks(range(len(rows)), [label for label, _, _ in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    axes.set_xlim(57.5, 62.0)
    axes.set_xlabel("BIRD dev questions answered right (%)", fontsize=FONT_SIZE)
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_average_by_step(path: Path) -> None:
    """Mean of the two seeds' held-out score at each eval step, ends labeled."""
    steps = list(HELDOUT_BY_STEP)
    averages = [mean(scores) for scores in HELDOUT_BY_STEP.values()]
    figure, axes = plt.subplots(figsize=(9.0, 2.6))
    axes.plot(steps, averages, color=ACCENT, linewidth=2, marker="o", markersize=5)
    for step, average in ((steps[0], averages[0]), (steps[-1], averages[-1])):
        axes.annotate(
            f"{average:.1f}%",
            (step, average),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            color=INK,
            fontsize=FONT_SIZE,
        )

    axes.set_title(
        "Score on 10 databases never seen in training",
        color=INK,
        fontsize=FONT_SIZE,
        loc="left",
    )
    axes.set_xticks(steps)
    axes.set_xlim(-4, 74)
    axes.set_ylim(50, 61)
    axes.set_xlabel("Training step", fontsize=FONT_SIZE)
    axes.set_ylabel("Answered right (%)", fontsize=FONT_SIZE)
    axes.grid(axis="y", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = (
        "dbscout"  # stable element ids, so reruns diff cleanly
    )
    plot_bird_dev_by_training_data(OUT_DIR / "bird_dev_by_training_data.svg")
    plot_heldout_average_by_step(OUT_DIR / "heldout_average_by_step.svg")


if __name__ == "__main__":
    main()
