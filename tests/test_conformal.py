import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from conformal import aci_width, rolling_widths, same_regime_weights, weighted_quantile
from interval import conformal_quantile


@pytest.mark.parametrize("scores, alpha, expected", [
    ([3, 1, 2, 5, 4, 9, 7, 6, 8], 0.2, 8),
    ([10, 20, 30, 40, 50, 60], 0.5, 40),
    ([2, 9, 4, 7, 1, 8, 3, 6, 5], 0.1, 9),
    ([1, 2, 3, 4, 5, 6, 7, 8], 0.1, math.inf),
])
def test_quantile_by_hand(scores, alpha, expected):
    assert conformal_quantile(scores, alpha) == expected


def test_guarantee_on_independent_data():
    """With independent days, coverage must be 90%, even with extreme values."""
    rng = np.random.default_rng(0)
    samples = np.abs(rng.standard_t(3, size=(20000, 100)))
    covered = [row[-1] <= conformal_quantile(row[:-1], 0.1) for row in samples]
    assert np.mean(covered) == pytest.approx(0.9, abs=0.01)


def test_equal_weights_give_the_split_interval():
    scores = np.random.default_rng(0).exponential(size=250)
    assert weighted_quantile(scores, np.ones(250), 1.0, 0.1) == conformal_quantile(scores, 0.1)


def test_weights_follow_the_regime():
    np.testing.assert_allclose(same_regime_weights(np.array([0.0, 0.5, 1.0]), 1.0), [0, 0.5, 1])


def test_aci_level_outside_the_unit_interval():
    assert aci_width([1, 2, 3], -0.01) == math.inf
    assert aci_width([1, 2, 3], 1.0) == 0


def test_widths_do_not_see_the_future():
    rng = np.random.default_rng(0)
    returns, p = pd.Series(rng.normal(size=400)), pd.Series(rng.uniform(size=400))
    new_returns, new_p = returns.copy(), p.copy()
    new_returns.iloc[320:] *= 10
    new_p.iloc[321:] = 0.5
    before, after = rolling_widths(returns, p), rolling_widths(new_returns, new_p)
    pd.testing.assert_frame_equal(before.loc[:320], after.loc[:320])
    assert not np.allclose(before.loc[321:], after.loc[321:])
