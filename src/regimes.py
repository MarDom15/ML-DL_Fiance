"""Detect calm and turbulent market phases without looking at the future.

A hidden Markov model (HMM) assumes that the market is always in one of a few hidden states.
Here there are two, calm and turbulent, and a transition matrix gives the probability of moving
from one to the other. The model observes one number per day. Two choices are compared:
  - the daily log return;
  - the log of the daily range (high / low), a more precise measure of the day's volatility.

For each day t, the forecast uses only data up to day t-1:
  - the parameters are re-estimated every 30 days on all past days;
  - the state probabilities are updated day by day with the forward filter.

Run from the repository root:  python src/regimes.py
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from joblib import Parallel, delayed
from scipy.stats import norm

from leakage_study import load_prices

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {"btc": ROOT / "data" / "btc_usd_daily.csv", "sp500": ROOT / "data" / "sp500_daily.csv"}
FIRST_TRAINING_DAYS = 500
REFIT_EVERY = 30
N_STARTS = 5
EWMA_DECAY = 0.94  # RiskMetrics value for daily data
BOOTSTRAP_DRAWS = 2000
BLOCK_DAYS = 20  # days drawn together, because volatility is similar from one day to the next


def daily_series(prices):
    """Return the log return in percent and the log of the daily range."""
    return pd.DataFrame({
        "return": 100 * np.log(prices["close"]).diff(),
        "log_range": np.log(100 * np.log(prices["high"] / prices["low"])),
    }).dropna()


def fit_hmm(observations):
    """Fit a two-state HMM from several starting points and keep the best.

    The order of the two states is arbitrary: callers identify the turbulent one by its volatility.
    """
    logging.getLogger("hmmlearn").setLevel(logging.ERROR)
    x = np.asarray(observations).reshape(-1, 1)
    fits = [GaussianHMM(2, n_iter=300, random_state=s).fit(x) for s in range(N_STARTS)]
    return max(fits, key=lambda model: model.score(x))


def forward_filter(observations, model):
    """Return P(state on day t | days before t) and P(state on day t | days up to t)."""
    x = np.asarray(observations)
    likelihood = norm.pdf(x[:, None], model.means_.ravel(), np.sqrt(model.covars_.ravel()))
    predicted = np.empty_like(likelihood)
    updated = np.empty_like(likelihood)
    prior = model.startprob_
    for t in range(len(x)):
        predicted[t] = prior
        posterior = prior * likelihood[t]
        updated[t] = posterior / posterior.sum()
        prior = updated[t] @ model.transmat_
    return predicted, updated


def return_std_by_state(returns, probabilities):
    """Standard deviation of the returns in each state, with mean zero, weighted by probability."""
    squared = np.asarray(returns)[:, None] ** 2
    return np.sqrt((probabilities * squared).sum(axis=0) / probabilities.sum(axis=0))


def forecast_block(returns, observations, start):
    """Train on the days before `start`, then forecast the next REFIT_EVERY days one by one."""
    end = min(start + REFIT_EVERY, len(returns))
    model = fit_hmm(observations[:start])
    predicted, updated = forward_filter(observations[:end], model)
    std = return_std_by_state(returns[:start], updated[:start])
    calm, turbulent = np.argsort(std)
    density = predicted[start:, calm] * norm.pdf(returns[start:end], 0, std[calm])
    density += predicted[start:, turbulent] * norm.pdf(returns[start:end], 0, std[turbulent])
    return predicted[start:, turbulent], np.log(density)


def causal_forecasts(returns, observations):
    """Return P(turbulent) and the log density of the return, forecast one day ahead."""
    starts = range(FIRST_TRAINING_DAYS, len(returns), REFIT_EVERY)
    blocks = Parallel(n_jobs=-1)(
        delayed(forecast_block)(returns.to_numpy(), observations.to_numpy(), s) for s in starts)
    index = returns.index[FIRST_TRAINING_DAYS:]
    probability, log_density = (np.concatenate(parts) for parts in zip(*blocks))
    return pd.Series(probability, index=index), pd.Series(log_density, index=index)


def full_sample_probabilities(returns, observations):
    """Leaky version: the parameters and the state of day t use all days, including t and later."""
    model = fit_hmm(observations)
    probabilities = model.predict_proba(observations.to_numpy().reshape(-1, 1))
    turbulent = np.argmax(return_std_by_state(returns, probabilities))
    return pd.Series(probabilities[:, turbulent], index=returns.index)


def simple_log_densities(returns):
    """Normal forecasts with mean zero and two simple volatility estimates from past returns."""
    constant = (returns ** 2).expanding().mean().shift(1)
    ewma = (returns ** 2).ewm(alpha=1 - EWMA_DECAY).mean().shift(1)
    return {name: pd.Series(norm.logpdf(returns, 0, np.sqrt(variance)), index=returns.index)
            for name, variance in [("Constant volatility", constant), ("EWMA volatility", ewma)]}


def summarise(returns, p_turbulent):
    """Describe the returns on the days labelled calm and turbulent."""
    turbulent = p_turbulent > 0.5
    rows = []
    for name, mask in [("calm", ~turbulent), ("turbulent", turbulent)]:
        episodes = (mask & ~mask.shift(1, fill_value=False)).sum()
        rows.append({
            "regime": name,
            "days": int(mask.sum()),
            "mean_episode_days": mask.sum() / episodes,
            "std_of_returns": returns[mask].std(),
            "share_moves_over_5pct": (returns[mask].abs() > 5).mean(),
        })
    return pd.DataFrame(rows)


def volatility_ratio_interval(returns, p_turbulent, seed=0):
    """95% block-bootstrap interval for std(turbulent days) / std(calm days)."""
    rng = np.random.default_rng(seed)
    values, turbulent = returns.to_numpy(), (p_turbulent > 0.5).to_numpy()
    n = len(values)
    ratios = []
    for _ in range(BOOTSTRAP_DRAWS):
        starts = rng.integers(0, n - BLOCK_DAYS + 1, size=n // BLOCK_DAYS)
        days = (starts[:, None] + np.arange(BLOCK_DAYS)).ravel()
        r, t = values[days], turbulent[days]
        ratios.append(r[t].std() / r[~t].std())
    return np.quantile(ratios, [0.025, 0.975])


def study_asset(prices):
    """Return the daily probabilities, the regime summary and the forecast scores for one asset."""
    series = daily_series(prices)
    returns = series["return"]
    days = returns.index[FIRST_TRAINING_DAYS:]
    daily = pd.DataFrame({"return": returns.loc[days]})
    densities = {name: d.loc[days] for name, d in simple_log_densities(returns).items()}
    summaries = []

    for label, column in [("return", "return"), ("range", "log_range")]:
        causal, densities[f"HMM on daily {label}"] = causal_forecasts(returns, series[column])
        leaky = full_sample_probabilities(returns, series[column]).loc[days]
        for version, probability in [("causal", causal), ("leaky", leaky)]:
            daily[f"p_turbulent_{label}_{version}"] = probability
            summary = summarise(daily["return"], probability)
            summary.insert(0, "version", version)
            summary.insert(0, "observation", label)
            summaries.append(summary)

    scores = pd.DataFrame({"mean_log_density": {k: v.mean() for k, v in densities.items()}})
    scores.index.name = "forecast"
    return daily, pd.concat(summaries), scores


def main():
    out = ROOT / "results"
    for asset, path in ASSETS.items():
        daily, summary, scores = study_asset(load_prices(path))
        daily.to_csv(out / f"regimes_daily_{asset}.csv", float_format="%.4f")
        summary.to_csv(out / f"regimes_summary_{asset}.csv", index=False, float_format="%.4f")
        scores.to_csv(out / f"regimes_forecast_scores_{asset}.csv", float_format="%.4f")
        print(f"\n{asset}: forecasts from {daily.index[0].date()} to {daily.index[-1].date()}")
        print(summary.to_string(index=False, float_format="%.3f"))
        print(scores.to_string(float_format="%.4f"))
        low, high = volatility_ratio_interval(daily["return"], daily["p_turbulent_range_causal"])
        print(f"Volatility ratio turbulent / calm, causal range model: 95% interval {low:.2f} to {high:.2f}")


if __name__ == "__main__":
    main()
