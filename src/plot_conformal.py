"""Draw figures/conformal.png from the results of conformal.py.

Run after conformal.py, from the repository root:  python src/plot_conformal.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from leakage_study import ROOT

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
METHODS = [("split", "Split conformal", "#257de0", "o"),
           ("aci", "ACI", "#f47230", "s"),
           ("regime", "Regime-weighted", "#00b894", "D")]
PANELS = [("sp500", "S&P 500, 2001 to 2018"), ("btc", "Bitcoin, 2022 to 2024")]


def main():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, width_ratios=[4, 3])
    for ax, (asset, title) in zip(axes, PANELS):
        results = pd.read_csv(ROOT / "results" / f"conformal_{asset}.csv")
        groups = ["all days", "calm", "turbulent"]
        labels = ["All days", "Calm", "Turbulent"]
        if asset == "sp500":
            groups.append(results["days"].iloc[-1])
            labels.append("Crisis, Sep 2008\nto Mar 2009")
        for i, (method, name, color, marker) in enumerate(METHODS):
            data = results[results["method"] == method].set_index("days").loc[groups]
            x = [g + 0.24 * (i - 1) for g in range(len(groups))]
            ax.vlines(x, 100 * data["coverage_low"], 100 * data["coverage_high"], color=color, linewidth=2)
            ax.plot(x, 100 * data["coverage"], marker, color=color, markersize=8,
                    markeredgecolor="white", markeredgewidth=1, label=name)
        ax.axhline(90, color=INK, linewidth=1, linestyle="--", zorder=0)
        ax.set_xticks(range(len(groups)), labels)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_title(title, loc="left", color=MUTED, fontsize=10)
        ax.yaxis.set_major_formatter("{x:.0f}%")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.tick_params(axis="x", labelcolor=INK)
        ax.spines[:].set_visible(False)
    axes[0].text(2.75, 90.3, "Target: 90%", color=INK, fontsize=9)
    fig.suptitle("Share of days inside the 90% interval", x=0.02, ha="left", color=INK, fontweight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncols=3, frameon=False, labelcolor=MUTED)
    fig.text(0.02, 0.01, "Lines: 95% block-bootstrap intervals. Not shown for the crisis, which is a single short period.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ROOT / "figures" / "conformal.png", dpi=200)


if __name__ == "__main__":
    main()
