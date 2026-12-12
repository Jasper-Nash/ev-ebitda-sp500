# Predicting EV/EBITDA for S&P 500 companies

Team: Jasper Nash, Akhil Lewis, Jaden Kwon

NYU Data Bootcamp (ECON-UB 232) final project. Bankers value companies with comparable company
analysis: find similar companies and use their median EV/EBITDA multiple. We tried a machine
learning version of that, predicting a company's EV/EBITDA from its fundamentals, and compared
it with just using the sector median.

## Notebooks

| Notebook | What it does | Colab |
|---|---|---|
| `notebooks/01_eda.ipynb` | cleaning rules, missing data, charts | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/01_eda.ipynb) |
| `notebooks/02_modeling.ipynb` | baselines, linear regression, decision tree, results table | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/02_modeling.ipynb) |

In Colab the notebooks read the data straight from this repo, so they run with nothing to upload.

## Data

- Tickers: the S&P 500 list on Wikipedia. Financials: yfinance. Target: `enterpriseToEbitda`.
- Downloaded once on 2026-12-12 with `src/data.py` and saved in `data/raw/`. 503 tickers requested,
  502 came back with data (FISV was empty, but it's a Financials company so it gets dropped anyway).
- Cleaning rules: drop Financials (77), negative EBITDA (1), multiples above 100 (6), and the second
  share class of Alphabet, Fox and News Corp (3, same company twice). 416 companies left.
  Cleaned table: `data/processed/model_table.csv`.
- To avoid leakage we leave out anything built from the stock price or EV (market cap, P/E, P/S,
  price/book, EV/revenue, forward multiples, beta, dividend yield) and measure size with log revenue.

## Results so far (first run)

Model predicts log(EV/EBITDA); errors are in multiples. CV = 5-fold cross-validation on the
training set (332 companies), test = 84 held-out companies, used once.

| Model | CV RMSE (sd) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| overall median | 10.36 (2.99) | 8.95 | 5.89 | -0.03 |
| sector median | 9.80 (3.03) | 8.37 | 5.39 | 0.10 |
| linear regression | 10.92 (2.17) | 9.30 | 5.92 | -0.11 |
| decision tree (depth 6, leaf 20) | 9.59 (3.07) | 9.27 | 5.90 | -0.10 |

A few companies have extreme values (debt-to-equity up to 4,623, earnings growth up to 13,000%),
which made linear regression blow up (it predicted 547x for one company). We take the log of
debt-to-equity and cap growth, ROE and payout ratio between -100% and +300% (fixed limits, so no
leakage). This fix was brainstormed with Claude. Missing values get a "was missing" flag too.

## Run it locally

```
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Then open the notebooks from the `notebooks/` folder. Only rerun `python src/data.py` if you
want a new snapshot (it takes about 10 minutes and changes all the numbers).

## Limits

- One snapshot in time: it explains today's multiples, it doesn't forecast them.
- Only today's index members (survivorship bias).
- About 400 companies, so test scores move a lot with the split. That's why we report the CV spread.
