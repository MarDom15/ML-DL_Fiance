# Bitcoin: from an illusory R² to honest uncertainty

In December 2024 I tried to predict the Bitcoin price and obtained R² = 0.9995. That result was wrong.
This repository shows why. It then estimates market regimes and the uncertainty of forecasts,
instead of trying to predict the price itself.

**Status:** all three steps are finished.

1. **Information leakage:** what remains of the original result after a correct evaluation (done)
2. **Market regimes:** calm and turbulent phases with a hidden Markov model, using past data only (done)
3. **Conformal prediction:** 90% intervals and their coverage in each regime (done)

## Step 1: what went wrong

The original model had two problems:

- **Same-day information.** It predicted the high of a day from the close, low and open of that same day.
  These values are only known when the day is over.
- **Random split.** Test days were surrounded by training days, so the model was not tested on the future.

I corrected the problems one at a time. Each model is compared with a naive forecast: the last known close,
or "no change" for returns. *Skill* is the reduction in squared error compared with that forecast.
Zero means that the model adds nothing.

Results for linear regression, the best model of the original project:

| Setup | Target | Split | R² | Skill vs naive |
|---|---|---|---|---|
| 1. Original | same-day high | random | 0.9995 | +87.0% |
| 2. Chronological split only | same-day high | chronological | 0.9978 | +89.5% |
| 3. Next-day target only | next-day close | random | 0.9955 | -0.6% |
| 4. Both corrected | next-day close | chronological | 0.9796 | -2.3% |
| 5. Both corrected, returns | next-day log return | chronological | -0.0012 | +0.6% |

![Skill of linear regression in the five setups](figures/leakage_study.png)

What this shows:

- **The same-day information creates the apparent skill.** It disappears as soon as the target is the next day.
- **A high R² on prices proves nothing.** Setup 4 still has R² = 0.98, yet it is slightly worse than the naive
  forecast. Prices move slowly relative to their overall range, so repeating the last price already gives a high R².
- **The random split hides a second weakness.** With a chronological split, random forest and XGBoost fall to
  R² of 0.54 and 0.52 on the next-day close. The test period reaches prices above any seen in training, and
  tree models cannot extrapolate.

All 15 results are in [`results/leakage_study.csv`](results/leakage_study.csv).

**Limits:** one asset, one chronological split (test period from December 2023) and default model settings.
The small differences around zero in setups 3 to 5 were not tested for significance.

## Step 2: calm and turbulent phases

A hidden Markov model assumes that each day belongs to a hidden state, here calm or turbulent, and that the market
moves between states with fixed probabilities. For each day, the forecast uses only earlier days: the parameters are
re-estimated every 30 days, and the state probabilities are updated daily with the forward filter. The first 500 days
are used for training only, which leaves 1,300 forecast days from May 2021.

I compared two observations, and for each one a *causal* version (past data only) and a *leaky* version
(the whole sample, future included):

| Observation | Version | Turbulent days | Return std, calm | Return std, turbulent |
|---|---|---|---|---|
| Daily return | causal | 33 | 3.08% | 3.01% |
| Daily return | leaky | 253 | 1.59% | 6.20% |
| Daily range (high / low) | **causal** | 462 | 2.83% | 3.49% |
| Daily range (high / low) | leaky | 598 | 2.18% | 3.88% |

![Turbulent phases, causal and leaky versions](figures/regimes.png)

What this shows:

- **Looking at the future exaggerates the regimes.** On daily returns, the leaky version seems to separate calm and
  turbulent days perfectly, but it uses the return of the day it labels. The causal version finds no difference.
- **On daily returns, the model finds isolated extreme days, not phases.** I started with this version, and it failed.
  I then switched to the daily range, a more precise measure of daily volatility.
- **With the daily range, the causal phases are usable but modest.** Turbulent days are 1.24 times as volatile as calm
  ones (95% block-bootstrap interval: 1.02 to 1.39), and a turbulent phase lasts 8 days on average.

Average log density of the next return (higher is better):

| Forecast | Score |
|---|---|
| Constant volatility | -2.572 |
| EWMA volatility | -2.528 |
| HMM on daily range | -2.497 |
| HMM on daily return | -2.464 |

The HMM on returns scores best although its regimes are not usable, probably because mixing two normal distributions
allows for extreme days. A good density score is therefore not evidence of real regimes.

### Check on the S&P 500

The switch to the daily range was made after seeing the first Bitcoin result. I therefore ran exactly the same code and
settings on another market, the S&P 500 (4,530 forecast days from December 2000 to December 2018, including the 2008 crisis):

| Observation | Version | Turbulent days | Return std, calm | Return std, turbulent |
|---|---|---|---|---|
| Daily return | causal | 984 | 0.85% | 1.99% |
| Daily range (high / low) | **causal** | 1,336 | 0.76% | 1.86% |

- **The daily range works here too, and more clearly.** Turbulent days are 2.4 times as volatile as calm ones
  (95% block-bootstrap interval: 2.08 to 2.84), and a turbulent phase lasts 20 days on average.
- **The failure on daily returns is specific to Bitcoin.** On the S&P 500, both observations give usable phases.
- **The HMM does not beat a simple method here.** EWMA volatility has the best density score (-1.367, against -1.393
  for the HMM on the daily range).

**Limits:** the Bitcoin bootstrap interval does not account for the change of observation. The score differences were
not tested for significance.

## Step 3: 90% intervals

Step 1 found no usable prediction of the return, so the point forecast is zero and every interval is [-width, +width].
The width comes from the absolute returns of the last 250 days. Three methods choose it differently:

- **Split conformal:** every past day counts the same. The core is one short function, [`src/interval.py`](src/interval.py).
- **Adaptive conformal inference (ACI, Gibbs and Candès, 2021):** the interval becomes wider after a miss and slightly
  narrower after a hit.
- **Regime-weighted:** a past day counts more if it was probably in the same regime as today, according to step 2.

A 90% interval should contain the return on 90% of the days, ideally also within turbulent phases:

| Market | Days | Number | Split | ACI | Regime-weighted |
|---|---|---|---|---|---|
| S&P 500 | all | 4,280 | 89.5% | 89.8% | 90.6% |
| S&P 500 | calm | 3,067 | 93.3% | 91.8% | 91.7% |
| S&P 500 | turbulent | 1,213 | 79.9% | 84.7% | 87.9% |
| S&P 500 | Sep 2008 to Mar 2009 | 146 | 71.9% | 86.3% | 73.3% |
| Bitcoin | all | 1,050 | 90.4% | 90.0% | 91.0% |
| Bitcoin | calm | 772 | 90.5% | 90.2% | 90.8% |
| Bitcoin | turbulent | 278 | 89.9% | 89.6% | 91.4% |

![Coverage of the three methods by regime](figures/conformal.png)

What this shows:

- **Good average coverage can hide failures.** On the S&P 500, split conformal covers 89.5% of all days but only 79.9%
  of turbulent days.
- **Knowing the regime helps on the S&P 500.** Regime weighting covers 87.9% of turbulent days and has a better interval
  score than split conformal (95% block-bootstrap interval of the difference: -0.44 to -0.23, lower is better). For ACI,
  the difference is not clear (-0.33 to 0.04).
- **It did not help in the 2008 crisis.** On average, 90% of the 250 calibration days were already labelled turbulent, so
  the weights changed almost nothing. Two regimes cannot tell an ordinary turbulent phase from an extreme one. ACI does
  better because it reacts to its own misses, but it also needs intervals 1.7 times as wide as split conformal.
- **On Bitcoin, the methods are equivalent.** Its phases differ less, and split conformal is already close to 90%.

**Limits:** two markets and one setting per method (250 days, ACI step 0.005, 90%). The 2008 result covers only 146
dependent days from a single crisis. The conformal guarantee assumes exchangeable days, which does not hold here: the
coverage above is measured, not guaranteed. A method based on current volatility was not compared, although EWMA
volatility gave better density forecasts than the regimes in step 2.

## Data

`data/btc_usd_daily.csv`: daily BTC-USD prices from Yahoo Finance, 1 January 2020 to 5 December 2024 (1,801 days, no gaps).

`data/sp500_daily.csv`: daily S&P 500 prices, 4 January 1999 to 31 December 2018 (5,031 trading days), exported from the
example data of the Python package [`arch`](https://github.com/bashtage/arch) 9.0.0.

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python src/leakage_study.py
python src/plot_leakage.py
python src/regimes.py
python src/plot_regimes.py
python src/conformal.py
python src/plot_conformal.py
python -m pytest
```

The tests change future prices and check that the model inputs stay the same. The same check detects the leak
in the original setup.

The original notebooks are kept in [`archive_2024/`](archive_2024/).
