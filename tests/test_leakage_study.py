import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from leakage_study import load_prices, make_dataset, split_index


@pytest.fixture(scope="module")
def prices():
    return load_prices()


def inputs_change_when_target_day_changes(prices, target, days_ahead):
    """Change every price of the target day and check whether the model inputs move."""
    day = 1000
    changed = prices.copy()
    changed.iloc[day + days_ahead:] *= 3
    X, _, naive = make_dataset(prices, target)
    X_new, _, naive_new = make_dataset(changed, target)
    date = prices.index[day]
    return not (np.allclose(X.loc[date], X_new.loc[date])
                and np.isclose(naive.loc[date], naive_new.loc[date]))


@pytest.mark.parametrize("target", ["next_day_close", "next_day_return"])
def test_corrected_inputs_do_not_see_the_target_day(prices, target):
    assert not inputs_change_when_target_day_changes(prices, target, days_ahead=1)


def test_the_check_detects_the_original_leak(prices):
    assert inputs_change_when_target_day_changes(prices, "same_day_high", days_ahead=0)


def test_target_is_the_following_day(prices):
    _, y, _ = make_dataset(prices, "next_day_close")
    assert y.iloc[10] == prices["close"].iloc[11]
    _, y, _ = make_dataset(prices, "next_day_return")
    date = prices.index[10]
    expected = 100 * np.log(prices["close"].iloc[11] / prices["close"].iloc[10])
    assert y.loc[date] == pytest.approx(expected)


def test_chronological_split_trains_only_on_the_past():
    train, test = split_index(100, "chronological")
    assert train.max() < test.min()
    assert len(train) + len(test) == 100


def test_random_split_mixes_past_and_future():
    train, test = split_index(100, "random")
    assert train.max() > test.min()


def test_data_has_one_row_per_day(prices):
    assert (prices.index.to_series().diff().dropna().dt.days == 1).all()
