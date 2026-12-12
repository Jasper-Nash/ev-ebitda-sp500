"""Download the S&P 500 ticker list and each company's fundamentals from yfinance.

Run once from the project folder:
    python src/data.py --test     (10 tickers, to check it works)
    python src/data.py            (all tickers, saves data/raw/sp500_fundamentals_<date>.csv)
"""

import sys
import time
from datetime import date
from io import StringIO

import pandas as pd
import requests
import yfinance as yf

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

# Fields we keep from yfinance's .info dictionary.
# Some are only kept for cleaning or reference (ebitda, enterpriseValue, marketCap)
# and must NOT be used as model features -- see the leakage rules in the README.
INFO_FIELDS = [
    "enterpriseToEbitda",  # the target
    "ebitda",              # used to drop negative/missing EBITDA
    "enterpriseValue",     # reference only, not a feature
    "marketCap",           # reference only, not a feature
    "totalRevenue",
    "revenueGrowth",
    "earningsGrowth",
    "grossMargins",
    "ebitdaMargins",
    "operatingMargins",
    "profitMargins",
    "returnOnAssets",
    "returnOnEquity",
    "debtToEquity",
    "currentRatio",
    "quickRatio",
    "payoutRatio",
    "fullTimeEmployees",
    "totalDebt",
    "totalCash",
    "freeCashflow",
    "operatingCashflow",
    "sector",
    "industry",
]


def get_sp500_tickers():
    """Read the current S&P 500 table from Wikipedia."""
    # Wikipedia blocks requests without a browser-style User-Agent header.
    headers = {"User-Agent": "Mozilla/5.0 (student data project)"}
    html = requests.get(WIKI_URL, headers=headers, timeout=30).text
    table = pd.read_html(StringIO(html))[0]
    table = table[["Symbol", "Security", "GICS Sector", "GICS Sub-Industry"]]
    table.columns = ["ticker", "name", "gics_sector", "gics_sub_industry"]
    # yfinance writes class shares with a dash: BRK.B -> BRK-B
    table["ticker"] = table["ticker"].str.replace(".", "-", regex=False)
    return table


def get_fundamentals(ticker):
    """Return one row (a dict) of yfinance fields for a ticker."""
    info = yf.Ticker(ticker).info
    row = {"ticker": ticker}
    for field in INFO_FIELDS:
        row[field] = info.get(field)  # None if yfinance does not have it
    return row


def download_all(tickers, pause=0.5):
    """Loop over tickers, pausing between requests. Failures are recorded, not hidden."""
    rows = []
    failed = []
    for i, ticker in enumerate(tickers, start=1):
        try:
            row = get_fundamentals(ticker)
            rows.append(row)
            # yfinance sometimes returns an almost empty answer instead of an error
            if row["totalRevenue"] is None and row["enterpriseToEbitda"] is None:
                failed.append(ticker)
                print(f"  empty: {ticker} (no revenue and no EV/EBITDA)")
        except Exception as error:
            failed.append(ticker)
            print(f"  failed: {ticker} ({error})")
        if i % 50 == 0:
            print(f"{i} / {len(tickers)} done")
        time.sleep(pause)
    return pd.DataFrame(rows), failed


if __name__ == "__main__":
    test_run = "--test" in sys.argv

    companies = get_sp500_tickers()
    print("tickers from Wikipedia:", len(companies))
    if test_run:
        companies = companies.head(10)

    fundamentals, failed = download_all(companies["ticker"].tolist())
    data = companies.merge(fundamentals, on="ticker", how="left")
    data["download_date"] = date.today().isoformat()

    print("rows downloaded:", len(fundamentals), "| failed:", len(failed), failed)
    if test_run:
        print(data.head(10).T)
    else:
        path = f"data/raw/sp500_fundamentals_{date.today().isoformat()}.csv"
        data.to_csv(path, index=False)
        print("saved", path)
