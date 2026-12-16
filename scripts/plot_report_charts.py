"""Draw docs/report.md's comparison chart as an SVG in docs/img/.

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
    ("dbscout, Qwen3-4B\n(1 sample, T 0.6; runs 8b, 9)", 58.5, [60.3, 60.6]),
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


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_vs_published(OUT_DIR / "report_vs_published.svg")
