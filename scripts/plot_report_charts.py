"""Draw docs/report.md's charts as SVGs in docs/img/.

dbscout's numbers come from docs/results.md; the others from each paper's own table,
cited in docs/report.md. Rerun with:

    uv run --with matplotlib python scripts/plot_report_charts.py

matplotlib is not a dbscout dependency; `uv run --with` brings it in for this run only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "img"

# (label, untrained start, trained scores) on BIRD dev (%), each pair from one table of
# one paper, so start and end share that paper's prompt and decoding.
SYSTEMS = [
    ("dbscout, Qwen3-4B\n(1 sample, T 0.6; two seeds)", 58.5, [60.3, 60.6]),
    ("MTIR-SQL, Qwen3-4B\n(greedy; Table 4)", 47.6, [63.1]),
    ("SQL-R1-7B, Qwen2.5-Coder-7B\n(greedy; Table 8)", 58.2, [63.7]),
    (
        "Reasoning-SQL-7B, Qwen2.5-Coder-7B\n(Gemini schema linking; Table 2)",
        58.73,
        [64.01],
    ),
    ("OmniSQL-7B, Qwen2.5-Coder-7B\n(greedy, SFT only; Table 4)", 50.9, [63.9]),
    ("SQL-Trail-7B, Qwen2.5-Coder-7B\n(greedy; Table 1)", 50.9, [60.1]),
]

# Same inks as scripts/plot_readme_charts.py: readable on GitHub's light and dark pages.
INK = "#8a8a8a"
ACCENT = "#2f85e6"
FONT_SIZE = 10

# The per-run charts in report sections 3 and 4 (the README shows averages instead).
# BIRD dev answer accuracy (%), 1,534 questions. results.md, each launch's table
# (runs 4-7, 8b and 9 there). The report names the last two by seed.
BASE_BIRD_DEV = 58.5
RUNS = [
    ("SkyRL-SQL questions", 58.4),
    ("BIRD train", 58.0),
    ("BIRD, screened questions", 58.2),
    ("BIRD, 650 questions repeated", 58.6),
    ("BIRD + Spider, seed 42", 60.6),
    ("BIRD + Spider, seed 9 (saved)", 60.3),
]

# Held-out databases H (%), 204 questions x 5 samples. results.md, runs 8b and 9.
HELDOUT_BY_STEP = {
    "Seed 42": {
        0: 52.1,
        10: 54.6,
        20: 58.0,
        30: 56.6,
        40: 56.5,
        50: 57.7,
        60: 57.6,
        70: 58.7,
    },
    "Seed 9 (saved)": {
        0: 54.1,
        10: 53.3,
        20: 54.5,
        30: 56.1,
        40: 57.2,
        50: 58.7,
        60: 59.2,
        70: 58.9,
    },
}

ACCENT_2 = "#ee6c2c"
# The two seeds that cleared the base model, in the same color in both charts.
RUN_COLORS = {"Seed 42": ACCENT, "Seed 9 (saved)": ACCENT_2}
SEED_OF_RUN = {
    "BIRD + Spider, seed 42": "Seed 42",
    "BIRD + Spider, seed 9 (saved)": "Seed 9 (saved)",
}
RUN_CHART_FONT_SIZE = 11


def plot_vs_published(path: Path) -> None:
    """Dumbbell per system: grey dot untrained, blue dot(s) trained, value labels."""
    figure, axes = plt.subplots(figsize=(7.6, 4.2))
    rows = list(range(len(SYSTEMS)))[::-1]
    for row, (_, start, trained) in zip(rows, SYSTEMS):
        axes.plot([start, max(trained)], [row, row], color=INK, linewidth=1.5, zorder=1)
        axes.scatter([start], [row], color=INK, s=55, zorder=3)
        axes.scatter(trained, [row] * len(trained), color=ACCENT, s=55, zorder=3)
        axes.text(
            start - 0.4,
            row,
            f"{start:g}",
            color=INK,
            fontsize=FONT_SIZE,
            va="center",
            ha="right",
        )
        trained_text = " / ".join(f"{score:g}" for score in trained)
        axes.text(
            max(trained) + 0.4,
            row,
            trained_text,
            color=INK,
            fontsize=FONT_SIZE,
            va="center",
            ha="left",
        )

    axes.set_yticks(rows, [label for label, _, _ in SYSTEMS], fontsize=FONT_SIZE - 1)
    axes.set_xlim(43, 69)
    axes.set_xlabel(
        "BIRD dev execution accuracy (%): grey untrained, blue trained",
        fontsize=FONT_SIZE,
    )
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(INK)
    axes.tick_params(colors=INK, labelsize=FONT_SIZE)
    axes.tick_params(axis="y", length=0)
    axes.xaxis.label.set_color(INK)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def style_axes(axes: plt.Axes) -> None:
    """Grey text and spines, no top/right box, light vertical grid."""
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(INK)
    axes.tick_params(colors=INK, labelsize=RUN_CHART_FONT_SIZE)
    axes.xaxis.label.set_color(INK)
    axes.yaxis.label.set_color(INK)


def plot_bird_dev_by_run(path: Path) -> None:
    """Dot per run on BIRD dev, with the base model as a dashed reference line."""
    figure, axes = plt.subplots(figsize=(7.2, 3.0))
    labels = [label for label, _ in RUNS][::-1]
    scores = [score for _, score in RUNS][::-1]
    colors = [RUN_COLORS.get(SEED_OF_RUN.get(label, ""), INK) for label in labels]

    axes.axvline(BASE_BIRD_DEV, color=INK, linestyle="--", linewidth=1)
    axes.text(
        BASE_BIRD_DEV + 0.05,
        len(RUNS) - 0.45,
        f"base Qwen3-4B {BASE_BIRD_DEV}%",
        color=INK,
        fontsize=RUN_CHART_FONT_SIZE - 1,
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
            fontsize=RUN_CHART_FONT_SIZE,
            va="center",
            ha="left" if right else "right",
        )

    axes.set_yticks(range(len(labels)), labels)
    axes.set_ylim(-0.6, len(RUNS) - 0.1)
    axes.set_xlim(57.3, 61.2)
    axes.set_xticks([57.5, 58.0, 58.5, 59.0, 59.5, 60.0, 60.5, 61.0])
    axes.set_xlabel("BIRD dev answer accuracy (%)", fontsize=RUN_CHART_FONT_SIZE)
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_by_step(path: Path) -> None:
    """Each run's held-out-databases score at each eval step, named at the line ends."""
    figure, axes = plt.subplots(figsize=(7.2, 2.6))
    # Seed 42 starts lower and ends lower, so its labels go below its points and
    # seed 9's above: the two end values are only 0.2 points apart.
    label_offsets = {"Seed 42": -14, "Seed 9 (saved)": 7}
    for run, by_step in HELDOUT_BY_STEP.items():
        steps = list(by_step)
        axes.plot(
            steps,
            list(by_step.values()),
            color=RUN_COLORS[run],
            linewidth=2,
            marker="o",
            markersize=5,
        )
        for step, text in (
            (steps[0], f"{by_step[steps[0]]}%"),
            (steps[-1], f"{run} {by_step[steps[-1]]}%"),
        ):
            axes.annotate(
                text,
                (step, by_step[step]),
                textcoords="offset points",
                xytext=(4, label_offsets[run]),
                ha="left",
                color=INK,
                fontsize=RUN_CHART_FONT_SIZE,
            )

    axes.set_xticks(steps)
    axes.set_xlim(-3, 82)
    axes.set_ylim(50, 61)
    axes.set_xlabel("Training step", fontsize=RUN_CHART_FONT_SIZE)
    axes.set_ylabel("Held-out databases (%)", fontsize=RUN_CHART_FONT_SIZE)
    axes.grid(axis="y", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_vs_published(OUT_DIR / "report_vs_published.svg")
    # Stable element ids for these two, so reruns diff cleanly.
    with plt.rc_context({"svg.hashsalt": "dbscout"}):
        plot_bird_dev_by_run(OUT_DIR / "bird_dev_by_run.svg")
        plot_heldout_by_step(OUT_DIR / "heldout_by_step.svg")
