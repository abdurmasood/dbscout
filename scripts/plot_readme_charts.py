"""Draw the README's two results charts as SVGs in docs/img/.

Every number comes from docs/results.md; edit RUNS, BASE_BIRD_DEV or HELDOUT_BY_STEP
here when a new run lands there, then rerun:

    uv run --with matplotlib python scripts/plot_readme_charts.py

matplotlib is not a dbscout dependency; `uv run --with` brings it in for this run only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "img"

# BIRD dev answer accuracy (%), 1,534 questions. results.md, each launch's table.
BASE_BIRD_DEV = 58.5
RUNS = [
    ("Run 4: SkyRL-SQL questions", 58.4),
    ("Run 5: BIRD train", 58.0),
    ("Run 6: BIRD, screened questions", 58.2),
    ("Run 7: BIRD, 650 questions repeated", 58.6),
    ("Run 8b: BIRD + Spider", 60.6),
]
HIGHLIGHT = "Run 8b: BIRD + Spider"

# Run 8b's held-out databases H (%), 204 questions x 5 samples. results.md, run 8b.
HELDOUT_BY_STEP = {
    0: 52.1,
    10: 54.6,
    20: 58.0,
    30: 56.6,
    40: 56.5,
    50: 57.7,
    60: 57.6,
    70: 58.7,
}

# One SVG must read on GitHub's light (#ffffff) and dark (#0d1117) pages: transparent
# background, mid-grey ink, one blue that keeps 3:1 contrast on both.
INK = "#8a8a8a"
ACCENT = "#2f85e6"
FONT_SIZE = 11


def style_axes(axes: plt.Axes) -> None:
    """Grey text and spines, no top/right box, light vertical grid."""
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(INK)
    axes.tick_params(colors=INK, labelsize=FONT_SIZE)
    axes.xaxis.label.set_color(INK)
    axes.yaxis.label.set_color(INK)


def plot_bird_dev_by_run(path: Path) -> None:
    """Dot per run on BIRD dev, with the base model as a dashed reference line."""
    figure, axes = plt.subplots(figsize=(7.2, 2.6))
    labels = [label for label, _ in RUNS][::-1]
    scores = [score for _, score in RUNS][::-1]
    colors = [ACCENT if label == HIGHLIGHT else INK for label in labels]

    axes.axvline(BASE_BIRD_DEV, color=INK, linestyle="--", linewidth=1)
    axes.text(
        BASE_BIRD_DEV + 0.05,
        len(RUNS) - 0.45,
        f"base Qwen3-4B {BASE_BIRD_DEV}%",
        color=INK,
        fontsize=FONT_SIZE - 1,
        ha="left",
        va="bottom",
    )
    axes.scatter(scores, range(len(labels)), color=colors, s=60, zorder=3)
    # Value labels sit on the side away from the base line so the line never crosses them.
    for row, (score, color) in enumerate(zip(scores, colors)):
        right = score > BASE_BIRD_DEV
        axes.text(
            score + (0.1 if right else -0.1),
            row,
            f"{score}%",
            color=color,
            fontsize=FONT_SIZE,
            va="center",
            ha="left" if right else "right",
        )

    axes.set_yticks(range(len(labels)), labels)
    axes.set_ylim(-0.6, len(RUNS) - 0.1)
    axes.set_xlim(57.3, 61.2)
    axes.set_xticks([57.5, 58.0, 58.5, 59.0, 59.5, 60.0, 60.5, 61.0])
    axes.set_xlabel("BIRD dev answer accuracy (%)", fontsize=FONT_SIZE)
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_by_step(path: Path) -> None:
    """Run 8b's held-out-databases score at each eval step."""
    figure, axes = plt.subplots(figsize=(7.2, 2.6))
    steps = list(HELDOUT_BY_STEP)
    scores = list(HELDOUT_BY_STEP.values())

    axes.plot(steps, scores, color=ACCENT, linewidth=2, marker="o", markersize=5)
    # Start label below its point (the line leaves upward), end label above.
    for step, offset in ((steps[0], (6, -16)), (steps[-1], (0, 8))):
        axes.annotate(
            f"{HELDOUT_BY_STEP[step]}%",
            (step, HELDOUT_BY_STEP[step]),
            textcoords="offset points",
            xytext=offset,
            ha="center",
            color=INK,
            fontsize=FONT_SIZE,
        )

    axes.set_xticks(steps)
    axes.set_ylim(50, 61)
    axes.set_xlabel("Training step", fontsize=FONT_SIZE)
    axes.set_ylabel("Held-out databases (%)", fontsize=FONT_SIZE)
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
    plot_bird_dev_by_run(OUT_DIR / "bird_dev_by_run.svg")
    plot_heldout_by_step(OUT_DIR / "heldout_by_step.svg")


if __name__ == "__main__":
    main()
