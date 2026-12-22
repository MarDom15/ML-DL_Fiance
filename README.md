# Bitcoin: from an illusory R² to honest uncertainty

In December 2024 I tried to predict the Bitcoin price and obtained R² = 0.9995. That result was wrong.
This repository shows why. The next steps will estimate market regimes and the uncertainty of forecasts,
instead of trying to predict the price itself.

**Status:** step 1 of 3 is finished.

1. **Information leakage:** what remains of the original result after a correct evaluation (done)
2. **Market regimes:** calm and turbulent phases with a hidden Markov model, using past data only (planned)
3. **Conformal prediction:** 90% intervals and their coverage in each regime (planned)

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

## Data

`data/btc_usd_daily.csv`: daily BTC-USD prices from Yahoo Finance, 1 January 2020 to 5 December 2024 (1,801 days, no gaps).

## Run it

Tested with Python 3.13.

```bash
pip install -r requirements.txt
python src/leakage_study.py
python src/plot_leakage.py
python -m pytest
```

The tests change future prices and check that the model inputs stay the same. The same check detects the leak
in the original setup.

The original notebooks are kept in [`archive_2024/`](archive_2024/).
