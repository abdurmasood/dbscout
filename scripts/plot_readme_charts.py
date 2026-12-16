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
# 897+2; BIRD train + Spider: run 9, the saved model, 897+28, and run 8b, the same
# training with another seed (its model was not kept), 897+32. Counts, not rounded
# percentages, so the average is exact.
BIRD_DEV_QUESTIONS = 1534
BASE_CORRECT = 897
BIRD_TRAIN_ONLY_CORRECT = [890, 893, 899]
SAVED_MODEL_CORRECT = 925
REPEAT_OTHER_SEED_CORRECT = 929

# The saved model's run (run 9 in results.md): held-out databases (%), 204 questions x 5
# samples, after each training step.
HELDOUT_BY_STEP = {
    0: 54.1,
    10: 53.3,
    20: 54.5,
    30: 56.1,
    40: 57.2,
    50: 58.7,
    60: 59.2,
    70: 58.9,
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
    """Base, BIRD-train-only mean with its range, and the saved model with its repeat."""
    figure, axes = plt.subplots(figsize=(7.2, 2.4))
    base = percent(BASE_CORRECT)
    axes.axvline(base, color=INK, linestyle="--", linewidth=1)
    label_style = {"color": INK, "fontsize": FONT_SIZE, "va": "center"}

    axes.scatter([base], [2], color=INK, s=70, zorder=3)
    axes.text(base + 0.12, 2, f"{base:.1f}%", **label_style)

    low = percent(min(BIRD_TRAIN_ONLY_CORRECT))
    high = percent(max(BIRD_TRAIN_ONLY_CORRECT))
    average = percent(mean(BIRD_TRAIN_ONLY_CORRECT))
    axes.plot([low, high], [1, 1], color=INK, linewidth=2)
    for end in (low, high):
        axes.plot([end, end], [0.88, 1.12], color=INK, linewidth=2)
    axes.scatter([average], [1], color=INK, s=70, zorder=3)
    axes.text(
        high + 0.12, 1, f"{average:.1f}%  (range {low:.1f}–{high:.1f})", **label_style
    )

    saved = percent(SAVED_MODEL_CORRECT)
    repeat = percent(REPEAT_OTHER_SEED_CORRECT)
    axes.scatter([saved], [0], color=ACCENT, s=70, zorder=3)
    axes.text(saved - 0.12, 0, f"{saved:.1f}%", ha="right", **label_style)
    axes.scatter([repeat], [0], s=40, facecolors="none", edgecolors=ACCENT, zorder=3)
    axes.text(repeat + 0.1, 0, f"repeat, other seed: {repeat:.1f}%", **label_style)

    labels = [
        "RL on BIRD train + Spider\n(saved model)",
        "RL on BIRD train only\n(3 attempts)",
        "Base Qwen3-4B, untrained",
    ]
    axes.set_yticks(range(3), labels)
    axes.set_ylim(-0.6, 2.6)
    axes.set_xlim(57.5, 62.5)
    axes.set_xlabel("BIRD dev questions answered right (%)", fontsize=FONT_SIZE)
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_by_step(path: Path) -> None:
    """The saved model's held-out score at each eval step, ends labeled."""
    steps = list(HELDOUT_BY_STEP)
    scores = list(HELDOUT_BY_STEP.values())
    figure, axes = plt.subplots(figsize=(9.0, 2.6))
    axes.plot(steps, scores, color=ACCENT, linewidth=2, marker="o", markersize=5)
    for step, score in ((steps[0], scores[0]), (steps[-1], scores[-1])):
        axes.annotate(
            f"{score:.1f}%",
            (step, score),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            color=INK,
            fontsize=FONT_SIZE,
        )

    axes.set_title(
        "Saved model's score on 10 databases never seen in training",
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
    plot_heldout_by_step(OUT_DIR / "heldout_saved_model_by_step.svg")


if __name__ == "__main__":
    main()
