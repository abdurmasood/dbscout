"""Draw the README's charts as SVGs in docs/img/.

dbscout's numbers come from docs/results.md, the published ones from docs/report.md
section 5. Edit the constants below when a new run lands there, then rerun:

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

# Published systems on BIRD dev (%): (name, base model, untrained, trained), each pair
# from one table of one paper; docs/report.md section 5 cites them. dbscout comes first.
VS_PUBLISHED = [
    ("dbscout", "Qwen3-4B", 58.5, 60.3),
    ("MTIR-SQL", "Qwen3-4B", 47.6, 63.1),
    ("SQL-R1-7B", "Qwen2.5-Coder-7B", 58.2, 63.7),
    ("Reasoning-SQL-7B", "Qwen2.5-Coder-7B", 58.73, 64.01),
    ("OmniSQL-7B", "Qwen2.5-Coder-7B-Instruct", 50.9, 63.9),
    ("SQL-Trail-7B", "Qwen2.5-Coder-7B-Instruct", 50.9, 60.1),
]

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


def plot_vs_published(path: Path) -> None:
    """Dumbbell per system, untrained (hollow) to trained (filled); dbscout in blue."""
    figure, axes = plt.subplots(figsize=(7.2, 3.4))
    axes.set_xlim(44, 70)
    # The line starts at the hollow dot's edge, so it does not show through it.
    marker_size = 55
    points_per_unit = axes.get_window_extent().width * 72 / figure.dpi / 26
    dot_radius = (marker_size**0.5 / 2) / points_per_unit
    rows = list(range(len(VS_PUBLISHED)))[::-1]
    for row, (name, _, start, trained) in zip(rows, VS_PUBLISHED):
        color = ACCENT if name == "dbscout" else INK
        axes.plot([start + dot_radius, trained], [row, row], color=color, linewidth=1.5)
        axes.scatter([start], [row], s=marker_size, facecolors="none", edgecolors=color)
        axes.scatter([trained], [row], s=marker_size, color=color, zorder=3)
        label_style = {"color": color, "fontsize": FONT_SIZE, "va": "center"}
        axes.text(start - 0.45, row, f"{start:g}", ha="right", **label_style)
        gain = trained - start
        axes.text(
            trained + 0.45, row, f"{trained:g}  (+{gain:.1f})", ha="left", **label_style
        )

    axes.set_yticks(rows, [f"{name}\n{base}" for name, base, _, _ in VS_PUBLISHED])
    axes.set_ylim(-0.5, len(VS_PUBLISHED) - 0.5)
    axes.set_xlabel(
        "BIRD dev questions answered right (%): ○ untrained, ● trained",
        fontsize=FONT_SIZE,
    )
    axes.grid(axis="x", color=INK, alpha=0.25, linewidth=0.6)
    axes.set_axisbelow(True)
    style_axes(axes)
    axes.spines["left"].set_visible(False)
    axes.tick_params(axis="y", length=0)
    for tick_label in axes.get_yticklabels():
        if tick_label.get_text().startswith("dbscout"):
            tick_label.set_color(ACCENT)
            tick_label.set_fontweight("bold")
    figure.savefig(path, transparent=True, bbox_inches="tight", metadata={"Date": None})
    plt.close(figure)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = (
        "dbscout"  # stable element ids, so reruns diff cleanly
    )
    plot_bird_dev_by_training_data(OUT_DIR / "bird_dev_by_training_data.svg")
    plot_vs_published(OUT_DIR / "readme_vs_published.svg")


if __name__ == "__main__":
    main()
