# Predicting EV/EBITDA for S&P 500 companies

Team: Jasper Nash, Akhil Lewis, Jaden Kwon

Course: NYU Stern ECON-UB 232 — Final Project

In investment banking, comparable company analysis values a firm by applying the median valuation multiple (such as EV/EBITDA) of an operational peer group. This project evaluates a machine learning alternative: predicting firm-level EV/EBITDA multiples directly from financial fundamentals and benchmarking model performance against a standard sector-median heuristic.

## Notebooks

| Notebook | What it does | Colab |
|---|---|---|
| `notebooks/01_eda.ipynb` | cleaning rules, missing data, charts | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/01_eda.ipynb) |
| `notebooks/02_modeling.ipynb` | baselines, linear regression, decision tree, results table | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/02_modeling.ipynb) |
| `notebooks/03_more_models.ipynb` | random forest, gradient boosting, feature importance, KNN comps, clustering, all-models table | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/03_more_models.ipynb) |
| `notebooks/04_sentiment.ipynb` | FinBERT (Hugging Face) sentiment on news headlines, with vs. without | [open](https://colab.research.google.com/github/Jasper-Nash/ev-ebitda-sp500/blob/main/notebooks/04_sentiment.ipynb) |

All notebooks pull data directly from this repository when opened in Google Colab. No manual file uploads are required.

## Data

* **Universe & Sources:** S&P 500 constituents were sourced from Wikipedia, and financial fundamentals were retrieved via `yfinance` with `enterpriseToEbitda` as the target variable.
* **Data Snapshot:** Collected once on 2026-12-12 using `src/data.py` and archived in `data/raw/`. Of 503 requested tickers, 502 returned data (`FISV` returned empty, though it belongs to the Financials sector and would have been excluded regardless).
* **Sample Filtering:** To ensure valuation comparability, we excluded Financials (77), firms with negative EBITDA (1), extreme outliers with multiples exceeding 100x (6), and duplicate share classes for Alphabet, Fox, and News Corp (3). The resulting dataset contains 416 firms (`data/processed/model_table.csv`).
* **News Headlines:** The 10 most recent `yfinance` headlines per company (4,160 total) were collected on the same date via `src/sentiment.py` and saved to `data/raw/headlines_2026-12-12.csv`.
* **Leakage Prevention:** All variables derived from equity price or enterprise value—including market capitalization, P/E, P/S, P/B, EV/Revenue, forward multiples, beta, and dividend yield—were excluded from the feature set. Firm scale is proxied by log revenue.
* **Outlier & Missingness Handling:** Severe right-tail fundamentals (debt-to-equity ratios up to 4,623 and earnings growth up to 13,000%) caused linear regression predictions to diverge (reaching 547x for one firm). To stabilize estimation without introducing data leakage, we log-transformed debt-to-equity and capped growth metrics, ROE, and payout ratios to fixed bounds of -100% and +300% (preprocessing strategy developed in consultation with Claude). Binary missingness indicators were added alongside imputed features.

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
Launch any notebook from the `notebooks/` directory. Re-run `python src/data.py` or `python src/sentiment.py` only if you intend to pull a new market snapshot; doing so takes approximately 10 minutes and will change all reported figures.

## Limitations

* **Cross-Sectional Scope:** The dataset captures a single point in time; models explain contemporaneous valuation dispersion rather than forecasting future multiples.
* **Survivorship Bias:** The sample includes only current S&P 500 constituents.
* **Small-Sample Variance:** With 416 firms, held-out test performance is sensitive to the train-test split, motivating our focus on cross-validation spread.
* **High Fold Variance:** Cross-validation RMSE standard deviations (approximately 2–3x) exceed the performance differences between several competing models.
* **Hyperparameter Selection Optimism:** Reported CV metrics for tuned models reflect the best-performing configurations across shared folds and therefore carry mild optimistic bias.
* **Source Data Anomalies:** `yfinance` free cash flow values contain reporting inconsistencies (exceeding operating cash flow for certain firms).
* **Headline Coverage & Noise:** Restricting collection to 10 recent headlines per ticker yields sparse non-price coverage (typically 1–3 headlines per firm after filtering). Residual noise persists because many headlines primarily concern peer firms, and keyword filtering cannot remove all price-commentary leakage.
