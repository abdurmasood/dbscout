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

# BIRD dev (%) before and after training, each pair from one table of one paper, so start
# and end share that paper's prompt and decoding: (system, decoding and source, untrained
# start or None when the paper gives none, trained). docs/report.md section 5 cites them.
SYSTEMS = [
    (
        "dbscout, Qwen3-4B",
        "1 sample, temperature 0.6; second training run 60.6",
        58.5,
        60.3,
    ),
    ("MTIR-SQL, Qwen3-4B", "greedy; Table 4 (64.4 in Table 1)", 47.6, 63.1),
    ("SQL-R1-7B, Qwen2.5-Coder-7B", "greedy; Table 8", 58.2, 63.7),
    ("SQL-R1-7B", "vote of 8; Table 8", None, 66.6),
    (
        "Reasoning-SQL-7B, Qwen2.5-Coder-7B",
        "Gemini schema linking; Table 2",
        58.73,
        64.01,
    ),
    ("OmniSQL-7B, Qwen2.5-Coder-7B-Instruct", "greedy, SFT only; Table 4", 50.9, 63.9),
    ("OmniSQL-7B", "vote of 8; Table 4", 61.3, 66.1),
    ("SQL-Trail-7B, Qwen2.5-Coder-7B-Instruct", "greedy; Table 1", 50.9, 60.1),
    ("SQL-Trail-7B", "vote of 8; Table 1", 61.3, 64.2),
    ("SQL-Trail-3B, Qwen2.5-Coder-3B-Instruct", "greedy; Table 1", 45.2, 50.1),
    ("SQL-Trail-3B", "vote of 8; Table 1", 50.5, 55.1),
]

# Same inks as scripts/plot_readme_charts.py: readable on GitHub's light and dark pages.
INK = "#8a8a8a"
ACCENT = "#2f85e6"
FONT_SIZE = 10

# The per-run charts in report sections 3 and 4 (the README shows averages instead).
# BIRD dev answer accuracy (%), 1,534 questions. results.md, each launch's table
# (runs 4-7, 8b and 9 there); cost is the drop in the RunPod balance, from the same
# tables. The last two are named as in the README: (change, steps and cost, run, score).
BASE_BIRD_DEV = 58.5
RUNS = [
    ("359 SkyRL-SQL-653 questions, 1/0/−1 reward", "30 steps, $55.72", None, 58.4),
    ("BIRD train, 8,318 questions", "30 steps, $60.72", None, 58.0),
    ("BIRD train, 2,487 screened, partial credit", "30 steps, $61.82", None, 58.2),
    ("650 of those repeated, 200 held back", "30 steps, $61.55", None, 58.6),
    (
        "BIRD train + Spider, second training run",
        "70 steps, $130.82",
        "Second training run",
        60.6,
    ),
    (
        "BIRD train + Spider, dbscout",
        "70 steps, $155.83",
        "dbscout",
        60.3,
    ),
]

# BIRD dev answer accuracy (%) by BIRD's difficulty label, questions in brackets.
# results.md, runs 8b and 9: (split, base, second training run, dbscout).
BIRD_DEV_BY_DIFFICULTY = [
    ("Overall (1,534)", 58.5, 60.6, 60.3),
    ("Simple (925)", 66.3, 67.9, 68.3),
    ("Moderate (464)", 49.6, 50.6, 49.8),
    ("Challenging (145)", 37.2, 45.5, 42.8),
]

# Held-out databases, change against step 0 in points, paired by question, with its SE.
# results.md (runs 8b and 9) and the held-out-database plan: step -> (dH, SE).
HELDOUT_GAIN_BY_STEP = {
    "Second training run": {
        20: (5.98, 1.41),
        30: (4.51, 1.49),
        50: (5.69, 1.46),
        70: (6.67, 1.50),
    },
    "dbscout": {
        20: (0.39, 1.71),
        30: (1.96, 1.67),
        50: (4.61, 1.69),
        70: (4.80, 1.64),
    },
}

# Held-out databases H (%), 204 questions x 5 samples. results.md, runs 8b and 9.
HELDOUT_BY_STEP = {
    "Second training run": {
        0: 52.1,
        10: 54.6,
        20: 58.0,
        30: 56.6,
        40: 56.5,
        50: 57.7,
        60: 57.6,
        70: 58.7,
    },
    "dbscout": {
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
# The two runs that cleared the base model, in the same color in every chart.
RUN_COLORS = {"Second training run": ACCENT, "dbscout": ACCENT_2}
RUN_CHART_FONT_SIZE = 11


def plot_vs_published(path: Path) -> None:
    """Dumbbell per system, untrained (hollow) to trained (filled); dbscout in orange."""
    figure, axes = plt.subplots(figsize=(7.6, 5.6))
    axes.set_xlim(42, 72)
    # The line starts at the hollow dot's edge, so it does not show through it.
    marker_size = 50
    points_per_unit = axes.get_window_extent().width * 72 / figure.dpi / 30
    dot_radius = (marker_size**0.5 / 2) / points_per_unit
    rows = list(range(len(SYSTEMS)))[::-1]
    for row, (system, _, start, trained) in zip(rows, SYSTEMS):
        color = ACCENT_2 if system.startswith("dbscout") else INK
        label_style = {"color": color, "fontsize": FONT_SIZE, "va": "center"}
        trained_text = f"{trained:.1f}"
        if start is not None:
            axes.plot(
                [start + dot_radius, trained], [row, row], color=color, linewidth=1.5
            )
            axes.scatter(
                [start], [row], s=marker_size, facecolors="none", edgecolors=color
            )
            axes.text(start - 0.45, row, f"{start:.1f}", ha="right", **label_style)
            trained_text += f"  (+{trained - start:.1f})"
        axes.scatter([trained], [row], s=marker_size, color=color, zorder=3)
        axes.text(trained + 0.45, row, trained_text, ha="left", **label_style)

    labels = [f"{system}\n{detail}" for system, detail, _, _ in SYSTEMS]
    axes.set_yticks(rows, labels, fontsize=FONT_SIZE - 1)
    axes.set_ylim(-0.5, len(SYSTEMS) - 0.5)
    axes.set_xlabel(
        "BIRD dev execution accuracy (%): ○ untrained, ● trained", fontsize=FONT_SIZE
    )
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(INK)
    axes.tick_params(colors=INK, labelsize=FONT_SIZE)
    axes.tick_params(axis="y", length=0, labelsize=FONT_SIZE - 1)
    axes.xaxis.label.set_color(INK)
    for tick_label in axes.get_yticklabels():
        if tick_label.get_text().startswith("dbscout"):
            tick_label.set_color(ACCENT_2)
            tick_label.set_fontweight("bold")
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
    figure, axes = plt.subplots(figsize=(7.2, 4.2))
    labels = [f"{change}\n{steps_and_cost}" for change, steps_and_cost, _, _ in RUNS]
    labels = labels[::-1]
    scores = [score for _, _, _, score in RUNS][::-1]
    colors = [RUN_COLORS.get(run, INK) for _, _, run, _ in RUNS][::-1]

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


def plot_bird_dev_by_difficulty(path: Path) -> None:
    """Grouped bars per difficulty: base and the two runs; series named in the first group."""
    figure, axes = plt.subplots(figsize=(7.2, 4.0))
    series = [("Base", INK), ("Second training run", ACCENT), ("dbscout", ACCENT_2)]
    bar_height = 0.26
    groups = list(range(len(BIRD_DEV_BY_DIFFICULTY)))[::-1]
    for group, (_, *scores) in zip(groups, BIRD_DEV_BY_DIFFICULTY):
        for index, ((name, color), score) in enumerate(zip(series, scores)):
            y = group + (1 - index) * bar_height
            axes.barh(y, score, height=bar_height * 0.9, color=color)
            text = f"{name} {score}%" if group == groups[0] else f"{score}%"
            axes.text(
                score + 0.6,
                y,
                text,
                color=color,
                fontsize=RUN_CHART_FONT_SIZE,
                va="center",
                ha="left",
            )

    axes.set_yticks(groups, [split for split, *_ in BIRD_DEV_BY_DIFFICULTY])
    axes.set_xlim(0, 85)
    axes.set_xlabel("BIRD dev answer accuracy (%)", fontsize=RUN_CHART_FONT_SIZE)
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_gain_by_step(path: Path) -> None:
    """Each run's paired held-out-databases gain over step 0, with one SE either side."""
    figure, axes = plt.subplots(figsize=(7.2, 3.0))
    axes.axhline(0, color=INK, linewidth=1)
    # The second training run sits left of each step and is labelled on its left;
    # dbscout on the right. Labels sit above their point, so dbscout's +0.4 stays clear
    # of the zero line.
    sides = {"Second training run": -1, "dbscout": 1}
    for run, by_step in HELDOUT_GAIN_BY_STEP.items():
        side = sides[run]
        steps = [step + side * 1.0 for step in by_step]
        gains = [gain for gain, _ in by_step.values()]
        errors = [error for _, error in by_step.values()]
        axes.errorbar(
            steps,
            gains,
            yerr=errors,
            color=RUN_COLORS[run],
            fmt="o",
            markersize=5,
            capsize=3,
            linewidth=1.2,
            label=run,
        )
        for step, gain, error in zip(steps, gains, errors):
            axes.text(
                step + side * 1.0,
                gain,
                f"{gain:+.1f}\nSE {error:.1f}",
                color=RUN_COLORS[run],
                fontsize=RUN_CHART_FONT_SIZE - 1,
                va="bottom",
                ha="left" if side > 0 else "right",
            )

    axes.set_xticks(list(HELDOUT_GAIN_BY_STEP["Second training run"]))
    axes.set_xlim(10, 80)
    axes.set_ylim(-2, 11)
    axes.set_xlabel("Training step", fontsize=RUN_CHART_FONT_SIZE)
    axes.set_ylabel("Held-out databases,\nchange vs step 0 (points)", fontsize=10)
    # The legend fills the empty space between steps 30 and 50.
    legend = axes.legend(
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(0.3, 1.0),
        fontsize=RUN_CHART_FONT_SIZE,
    )
    for text, run in zip(legend.get_texts(), HELDOUT_GAIN_BY_STEP):
        text.set_color(RUN_COLORS[run])
    axes.grid(axis="y", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def plot_heldout_by_step(path: Path) -> None:
    """Each run's held-out-databases score at each eval step, named at the line ends."""
    figure, axes = plt.subplots(figsize=(7.2, 2.6))
    # The second training run starts lower and ends lower, so its labels go below its
    # points and dbscout's above: the two end values are only 0.2 points apart.
    label_offsets = {"Second training run": -14, "dbscout": 7}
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
    # Stable element ids, so reruns diff cleanly.
    with plt.rc_context({"svg.hashsalt": "dbscout"}):
        plot_vs_published(OUT_DIR / "report_vs_published.svg")
        plot_bird_dev_by_run(OUT_DIR / "bird_dev_by_run.svg")
        plot_bird_dev_by_difficulty(OUT_DIR / "bird_dev_by_difficulty.svg")
        plot_heldout_by_step(OUT_DIR / "heldout_by_step.svg")
        plot_heldout_gain_by_step(OUT_DIR / "heldout_gain_by_step.svg")
