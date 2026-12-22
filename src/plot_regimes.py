"""Draw figures/regimes.png from results/regimes_daily_btc.csv.

Run after regimes.py, from the repository root:  python src/plot_regimes.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from leakage_study import ROOT, load_prices

ORANGE, INK, MUTED = "#f47230", "#191919", "#666666"
PANELS = [
    ("p_turbulent_range_causal", "Using past data only: what could be known at the time"),
    ("p_turbulent_range_leaky", "Using the whole sample: looks cleaner, but it knows the future"),
]


def main():
    daily = pd.read_csv(ROOT / "results" / "regimes_daily_btc.csv", index_col="date", parse_dates=True)
    close = load_prices()["close"].loc[daily.index] / 1000

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for ax, (column, title) in zip(axes, PANELS):
        ax.fill_between(daily.index, 0, 1, where=daily[column] > 0.5, step="mid",
                        transform=ax.get_xaxis_transform(), color=ORANGE, alpha=0.3, linewidth=0)
        ax.plot(close.index, close, color=INK, linewidth=1.3)
        ax.set_yscale("log")
        ax.set_yticks([20, 40, 80], ["$20k", "$40k", "$80k"])
        ax.minorticks_off()
        ax.set_title(title, loc="left", color=MUTED, fontsize=10)
        ax.tick_params(length=0, colors=MUTED)
        ax.spines[:].set_visible(False)
        ax.margins(x=0)
    fig.suptitle("Bitcoin price and turbulent phases found by the model",
                 x=0.02, ha="left", color=INK, fontweight="bold")
    fig.legend(handles=[Patch(color=ORANGE, alpha=0.3, label="Turbulent phase")],
               loc="upper right", frameon=False, labelcolor=MUTED)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "regimes.png", dpi=200)


if __name__ == "__main__":
    main()
