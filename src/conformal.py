"""Compare three ways of building 90% intervals for the next daily return.

Every interval is [-width, +width]: the point forecast is zero, because step 1 found no usable
prediction of the return. The three methods only differ in how they choose the width from the
absolute returns of the last 250 days (the calibration scores):
  - split conformal: every past day counts the same;
  - ACI (Gibbs and Candès, 2021): the target level moves after each hit or miss;
  - regime-weighted: past days count more when they were probably in the same regime as today.

Run after regimes.py, from the repository root:  python src/conformal.py
"""
import numpy as np
import pandas as pd

from interval import conformal_quantile
from leakage_study import ROOT

ALPHA = 0.1  # accepted share of misses: 90% intervals
CALIBRATION_DAYS = 250
ACI_STEP = 0.005  # value used by Gibbs and Candès
METHODS = ["split", "aci", "regime"]
CRISES = {
    "btc": {"Terra and FTX, May to Nov 2022": ("2022-05-01", "2022-11-30")},
    "sp500": {"Financial crisis, Sep 2008 to Mar 2009": ("2008-09-01", "2009-03-31")},
}
BOOTSTRAP_DRAWS = 2000
BLOCK_DAYS = 20


def same_regime_weights(p_past, p_today):
    """Probability that each past day was in the same regime as today."""
    return p_past * p_today + (1 - p_past) * (1 - p_today)


def weighted_quantile(scores, weights, weight_today, alpha):
    """Smallest score whose cumulative weight reaches 1 - alpha; today's weight counts as infinite."""
    order = np.argsort(scores)
    share = np.cumsum(weights[order]) / (weights.sum() + weight_today)
    position = np.searchsorted(share, 1 - alpha)
    return scores[order][position] if position < len(scores) else np.inf


def aci_width(scores, level):
    """The adaptive level can leave (0, 1): then the interval is infinite or empty."""
    if level <= 0:
        return np.inf
    if level >= 1:
        return 0.0
    return conformal_quantile(scores, level)


def rolling_widths(returns, p_turbulent):
    """Return the width chosen by each method for each day, using only the days before it."""
    scores, p = np.abs(returns.to_numpy()), p_turbulent.to_numpy()
    level = ALPHA
    rows = []
    for t in range(CALIBRATION_DAYS, len(scores)):
        past = slice(t - CALIBRATION_DAYS, t)
        widths = {
            "split": conformal_quantile(scores[past], ALPHA),
            "aci": aci_width(scores[past], level),
            "regime": weighted_quantile(scores[past], same_regime_weights(p[past], p[t]),
                                        same_regime_weights(p[t], p[t]), ALPHA),
        }
        rows.append(widths)
        missed = scores[t] > widths["aci"]
        level += ACI_STEP * (ALPHA - missed)
    return pd.DataFrame(rows, index=returns.index[CALIBRATION_DAYS:])


def interval_score(size, widths):
    """Interval width plus a penalty for each miss (lower is better)."""
    return 2 * widths + (2 / ALPHA) * (widths.rsub(size, axis=0)).clip(lower=0)


def block_bootstrap(values, mask, seed=0):
    """95% interval for the mean of `values` on the days in `mask`, drawing 20-day blocks."""
    rng = np.random.default_rng(seed)
    n = len(values)
    starts = rng.integers(0, n - BLOCK_DAYS + 1, size=(BOOTSTRAP_DRAWS, n // BLOCK_DAYS))
    days = (starts[..., None] + np.arange(BLOCK_DAYS)).reshape(BOOTSTRAP_DRAWS, -1)
    selected = mask[days]
    return np.quantile((values[days] * selected).sum(axis=1) / selected.sum(axis=1), [0.025, 0.975])


def evaluate(returns, p_turbulent, widths, crises):
    size = returns.loc[widths.index].abs()
    turbulent = p_turbulent.loc[widths.index] > 0.5
    groups = {"all days": pd.Series(True, index=widths.index), "calm": ~turbulent, "turbulent": turbulent}
    for name, (start, end) in crises.items():
        groups[name] = pd.Series((widths.index >= start) & (widths.index <= end), index=widths.index)

    # An infinite interval always covers. It is counted separately, and widths and scores are
    # averaged over the days on which all methods give a finite interval.
    finite = np.isfinite(widths).all(axis=1)
    scores = interval_score(size, widths.where(finite))
    turbulent_share = (p_turbulent > 0.5).rolling(CALIBRATION_DAYS).mean().shift(1).loc[widths.index]
    rows = []
    for group, mask in groups.items():
        for method in METHODS:
            covered = (size <= widths[method]).astype(float)
            low, high = np.nan, np.nan
            if group in ("all days", "calm", "turbulent"):
                low, high = block_bootstrap(covered.to_numpy(), mask.to_numpy())
            rows.append({
                "days": group, "method": method, "n": int(mask.sum()),
                "turbulent_share_in_calibration": turbulent_share[mask].mean(),
                "coverage": covered[mask].mean(), "coverage_low": low, "coverage_high": high,
                "infinite_days": int(np.isinf(widths.loc[mask, method]).sum()),
                "mean_width": widths.loc[mask & finite, method].mean(),
                "interval_score": scores.loc[mask, method].mean(),
            })
    differences = {m: block_bootstrap((scores[m] - scores["split"]).fillna(0).to_numpy(), finite.to_numpy())
                   for m in ("aci", "regime")}
    return pd.DataFrame(rows), differences


def main():
    for asset, crises in CRISES.items():
        daily = pd.read_csv(ROOT / "results" / f"regimes_daily_{asset}.csv", index_col="date", parse_dates=True)
        p_turbulent = daily["p_turbulent_range_causal"]
        widths = rolling_widths(daily["return"], p_turbulent)
        results, differences = evaluate(daily["return"], p_turbulent, widths, crises)
        widths.to_csv(ROOT / "results" / f"conformal_widths_{asset}.csv", float_format="%.4f")
        results.to_csv(ROOT / "results" / f"conformal_{asset}.csv", index=False, float_format="%.4f")
        print(f"\n{asset}: {widths.index[0].date()} to {widths.index[-1].date()}")
        print(results.to_string(index=False, float_format="%.3f"))
        for method, (low, high) in differences.items():
            print(f"Interval score, {method} minus split: 95% interval {low:.3f} to {high:.3f}")


if __name__ == "__main__":
    main()
