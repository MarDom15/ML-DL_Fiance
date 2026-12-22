"""Draw figures/leakage_study.png from results/leakage_study.csv.

Run after leakage_study.py, from the repository root:  python src/plot_leakage.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, INK, MUTED = "#257de0", "#191919", "#666666"
MODEL = "Linear regression"


def main():
    results = pd.read_csv(ROOT / "results" / "leakage_study.csv")
    skill = 100 * results[results["model"] == MODEL].set_index("setup")["skill_vs_naive"]

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh(skill.index, skill, height=0.5, color=BLUE)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=1)
    for row, value in enumerate(skill):
        ax.text(max(value, 0) + 1.5, row, f"{value:+.1f}%", va="center", color=INK)
    ax.set_xlim(-8, 105)
    ax.set_xlabel("Reduction in squared error compared with the last known close", color=MUTED)
    ax.xaxis.set_major_formatter("{x:.0f}%")
    ax.tick_params(length=0, colors=MUTED)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.spines[:].set_visible(False)
    fig.suptitle("The advantage disappears once the target is the next day",
                 x=0.02, ha="left", color=INK, fontweight="bold")
    ax.set_title("Linear regression, the best model of the 2024 project", loc="left",
                 x=0, color=MUTED, fontsize=10)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "leakage_study.png", dpi=200)


if __name__ == "__main__":
    main()
