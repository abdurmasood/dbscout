"""Draw the README's charts as SVGs in docs/img/.

dbscout's numbers come from docs/results.md, the published ones from docs/report.md
section 5. Edit the constants below when a new run lands there, then rerun:

    uv run --with matplotlib python scripts/plot_readme_charts.py

matplotlib is not a dbscout dependency; `uv run --with` brings it in for this run only.
"""

from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "img"

# BIRD dev questions answered right, out of 1,534. results.md gives percentages to one
# decimal plus each run's flips against the base model (wrong->right, right->wrong), and
# only these counts fit both: base 897 (58.5%); the saved model, run 9, 897+28 (60.3%).
BIRD_DEV_QUESTIONS = 1534
BASE_CORRECT = 897
SAVED_MODEL_CORRECT = 925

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


def plot_bird_dev_before_after(path: Path) -> None:
    """Two bars from zero: untrained Qwen3-4B and the saved dbscout model."""
    figure, axes = plt.subplots(figsize=(7.2, 1.5))
    rows = [
        ("Qwen3-4B, untrained", percent(BASE_CORRECT), INK),
        ("dbscout, trained", percent(SAVED_MODEL_CORRECT), ACCENT),
    ]
    positions = list(range(len(rows)))[::-1]
    for position, (_, value, color) in zip(positions, rows):
        axes.barh(position, value, height=0.5, color=color)
        axes.text(
            value + 1,
            position,
            f"{value:.1f}%",
            color=INK,
            fontsize=FONT_SIZE,
            va="center",
        )
    axes.set_yticks(positions, [name for name, _, _ in rows])
    axes.set_ylim(-0.6, len(rows) - 0.4)
    # The full 0-100 scale, so a 1.8-point gain looks as small as it is.
    axes.set_xlim(0, 100)
    axes.set_xlabel("BIRD dev questions answered right (%)", fontsize=FONT_SIZE)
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
        axes.text(start - 0.45, row, f"{start:.1f}", ha="right", **label_style)
        gain = trained - start
        axes.text(
            trained + 0.45,
            row,
            f"{trained:.1f}  (+{gain:.1f})",
            ha="left",
            **label_style,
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
    plot_bird_dev_before_after(OUT_DIR / "bird_dev_before_after.svg")
    plot_vs_published(OUT_DIR / "readme_vs_published.svg")


if __name__ == "__main__":
    main()
