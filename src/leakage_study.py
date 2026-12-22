"""How much of the original R² = 0.9995 survives a correct evaluation?

The 2024 project had two problems:
  1. It "predicted" the high of day t from the close, low and open of the same day t.
     Those values are only known once day t is over.
  2. It split the days at random, so the model was tested on days surrounded by training days.

This script removes the problems one at a time and compares each model with a naive
forecast that only uses the last known close.

Run from the repository root:  python src/leakage_study.py
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "btc_usd_daily.csv"
FEATURES = ["adj_close", "close", "low", "open", "volume"]
TEST_SIZE = 0.2
SEED = 42


@dataclass(frozen=True)
class Setup:
    name: str
    target: str  # "same_day_high", "next_day_close" or "next_day_return"
    split: str  # "random" or "chronological"


SETUPS = [
    Setup("1. Original (2024)", "same_day_high", "random"),
    Setup("2. Chronological split only", "same_day_high", "chronological"),
    Setup("3. Next-day target only", "next_day_close", "random"),
    Setup("4. Both corrected", "next_day_close", "chronological"),
    Setup("5. Both corrected, returns", "next_day_return", "chronological"),
]


def load_prices(path=DATA):
    prices = pd.read_csv(path, parse_dates=["date"], index_col="date")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("Dates must be sorted and unique")
    return prices


def make_dataset(prices, target):
    """Return features X, target y and the naive forecast, all indexed by the feature day."""
    X = prices[FEATURES]
    close = prices["close"]
    if target == "same_day_high":  # leaky: X already contains values from the target day
        y, naive = prices["high"], close.shift(1).fillna(prices["open"])
    elif target == "next_day_close":
        y, naive = close.shift(-1), close
    elif target == "next_day_return":  # log return in percent; naive forecast: no change
        log_return = 100 * np.log(close).diff()
        X = pd.DataFrame({"return": log_return, "abs_return": log_return.abs()})
        y, naive = log_return.shift(-1), pd.Series(0.0, index=close.index)
    else:
        raise ValueError(f"Unknown target: {target}")
    valid = X.notna().all(axis=1) & y.notna() & naive.notna()
    return X[valid], y[valid], naive[valid]


def split_index(n, split):
    """Return the positions of the training and test days."""
    if split == "random":
        return train_test_split(np.arange(n), test_size=TEST_SIZE, random_state=SEED)
    if split == "chronological":
        cut = int(n * (1 - TEST_SIZE))
        return np.arange(cut), np.arange(cut, n)
    raise ValueError(f"Unknown split: {split}")


def make_models():
    return {
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(random_state=SEED),
    }


def run_study(prices):
    rows = []
    for setup in SETUPS:
        X, y, naive = make_dataset(prices, setup.target)
        train, test = split_index(len(X), setup.split)
        y_test = y.iloc[test]
        naive_mse = mean_squared_error(y_test, naive.iloc[test])
        for model_name, model in make_models().items():
            model.fit(X.iloc[train], y.iloc[train])
            predicted = model.predict(X.iloc[test])
            mse = mean_squared_error(y_test, predicted)
            rows.append({
                "setup": setup.name,
                "model": model_name,
                "r2": r2_score(y_test, predicted),
                "rmse": np.sqrt(mse),
                "naive_rmse": np.sqrt(naive_mse),
                "skill_vs_naive": 1 - mse / naive_mse,
            })
    return pd.DataFrame(rows)


def main():
    results = run_study(load_prices())
    out = ROOT / "results" / "leakage_study.csv"
    out.parent.mkdir(exist_ok=True)
    results.to_csv(out, index=False, float_format="%.4f")
    print(results.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
