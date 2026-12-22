import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakage_study import load_prices
from regimes import (causal_forecasts, daily_series, fit_hmm, forward_filter,
                     full_sample_probabilities)

CHANGE_DAY = 545  # in the middle of a 30-day block


@pytest.fixture(scope="module")
def series():
    return daily_series(load_prices()).iloc[:620]


@pytest.fixture(scope="module")
def changed(series):
    """The same series with very different values from CHANGE_DAY onwards."""
    new = series.copy()
    new.iloc[CHANGE_DAY:, new.columns.get_loc("return")] *= 5
    new.iloc[CHANGE_DAY:, new.columns.get_loc("log_range")] += 2
    return new


def test_forecast_does_not_see_the_future(series, changed):
    before, _ = causal_forecasts(series["return"], series["log_range"])
    after, _ = causal_forecasts(changed["return"], changed["log_range"])
    last_same_day = series.index[CHANGE_DAY]  # its forecast only uses the days before it
    np.testing.assert_allclose(before.loc[:last_same_day], after.loc[:last_same_day])
    assert not np.allclose(before, after)


def test_the_check_detects_the_leaky_version(series, changed):
    before = full_sample_probabilities(series["return"], series["log_range"])
    after = full_sample_probabilities(changed["return"], changed["log_range"])
    assert not np.allclose(before.iloc[:CHANGE_DAY], after.iloc[:CHANGE_DAY], atol=0.01)


def test_filter_matches_hmmlearn_on_the_last_day(series):
    """On the last day there is no future left, so the filter and hmmlearn must agree."""
    x = series["log_range"].to_numpy()
    model = fit_hmm(x)
    _, updated = forward_filter(x, model)
    np.testing.assert_allclose(updated[-1], model.predict_proba(x.reshape(-1, 1))[-1], atol=1e-6)


def test_known_regimes_are_recovered():
    """Simulate a market with known phases and check that the forecast finds them."""
    rng = np.random.default_rng(1)
    turbulent = np.tile(np.repeat([False, True], 100), 5)
    log_range = pd.Series(rng.normal(np.where(turbulent, 2.0, 1.0), 0.4))
    returns = pd.Series(rng.normal(0, np.where(turbulent, 5.0, 2.0)))
    probability, _ = causal_forecasts(returns, log_range)
    assert ((probability > 0.5) == turbulent[probability.index]).mean() > 0.9
