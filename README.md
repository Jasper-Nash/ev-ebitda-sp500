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
| `notebooks/03_more_models.ipynb` | random forest, gradient boosting, feature importance, KNN comps, clustering, all-models table | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/03_more_models.ipynb) |
| `notebooks/04_sentiment.ipynb` | FinBERT (Hugging Face) sentiment on news headlines, with vs. without | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/04_sentiment.ipynb) |

In Colab the notebooks read the data straight from this repo, so they run with nothing to upload.

## Data

- Tickers: the S&P 500 list on Wikipedia. Financials: yfinance. Target: `enterpriseToEbitda`.
- Downloaded once on 2026-12-12 with `src/data.py` and saved in `data/raw/`. 503 tickers requested,
  502 came back with data (FISV was empty, but it's a Financials company so it gets dropped anyway).
- Cleaning rules: drop Financials (77), negative EBITDA (1), multiples above 100 (6), and the second
  share class of Alphabet, Fox and News Corp (3, same company twice). 416 companies left.
  Cleaned table: `data/processed/model_table.csv`.
- Headlines: the 10 most recent yfinance headlines for each of the 416 companies (4,160 total),
  downloaded the same day with `src/sentiment.py` and saved in `data/raw/headlines_2026-12-12.csv`.
- To avoid leakage we leave out anything built from the stock price or EV (market cap, P/E, P/S,
  price/book, EV/revenue, forward multiples, beta, dividend yield) and measure size with log revenue.

## Results

Models predict log(EV/EBITDA); errors are in multiples. CV = 5-fold cross-validation on the
training set (332 companies), test = 84 held-out companies, used once. All settings were
chosen by CV. Sorted by CV RMSE (from `figures/results_all_models.csv`):

| Model | CV RMSE (sd) | Test RMSE | Test MAE | Test R² |
|---|---|---|---|---|
| gradient boosting (learning rate 0.1, depth 3, 100 trees) | 8.70 (2.45) | 6.69 | 4.61 | 0.43 |
| random forest (300 trees, no depth limit, all features) | 8.97 (2.84) | 8.00 | 5.10 | 0.18 |
| decision tree (depth 6, leaf 20) | 9.59 (3.07) | 9.27 | 5.90 | -0.10 |
| sector median | 9.80 (3.03) | 8.37 | 5.39 | 0.10 |
| k-nearest neighbors (k = 15, distance-weighted) | 9.81 (2.91) | 7.95 | 5.17 | 0.19 |
| cluster median (k-means, 4 clusters) | 10.21 (3.03) | 8.34 | 5.48 | 0.11 |
| overall median | 10.36 (2.99) | 8.95 | 5.89 | -0.03 |
| linear regression | 10.92 (2.17) | 9.30 | 5.92 | -0.11 |

Other numbers from the notebooks:
- Top features in gradient boosting: revenue growth, log revenue, Energy sector, payout ratio,
  FCF margin (`figures/feature_importance.png`).
- 44% of KNN's comps are in the same sector as the company (random picks would give 13%).
- The best k-means setting (4 clusters) has one cluster with a single company, so it's really 3 groups.
- News sentiment (FinBERT, after removing headlines about the stock price) did not lower CV error:
  gradient boosting 9.30 without vs. 9.37 with, on the 271 training companies that have news
  (`figures/results_sentiment.csv`). These numbers are on that smaller group, so they can't be
  compared with the table above. 3,407 of 4,160 headlines were about the price and removed.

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
Then open the notebooks from the `notebooks/` folder. Only rerun `python src/data.py` or `python src/sentiment.py`
if you want a new snapshot (it takes about 10 minutes and changes all the numbers).

## Limits

- One snapshot in time: it explains today's multiples, it doesn't forecast them.
- Only today's index members (survivorship bias).
- About 400 companies, so test scores move a lot with the split. That's why we report the CV spread.
- The fold-to-fold spread of CV RMSE (sd about 2-3) is bigger than most of the gaps between models.
- The tuned models' CV scores are the best of several settings on the same folds, so they're a bit optimistic.
- yfinance's free cash flow field is noisy (for some companies it's bigger than operating cash flow).
- Headlines: only 10 recent ones per company, most about the stock price; after filtering, most
  companies have 1-3 left, many headlines are really about other companies, and the keyword filter
  still lets some price talk through.
