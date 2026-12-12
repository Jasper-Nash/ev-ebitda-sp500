"""Download recent yfinance news headlines for every company in our cleaned table.

Run once from the project folder (after 01_eda.ipynb has made data/processed/model_table.csv):
    python src/sentiment.py --test     (5 tickers, to check it works)
    python src/sentiment.py            (all tickers, saves data/raw/headlines_<date>.csv)

The FinBERT scoring itself happens in notebooks/04_sentiment.ipynb.
"""

import sys
import time
from datetime import date

import pandas as pd
import yfinance as yf


def get_headlines(ticker):
    """Return a list of dicts, one per headline yfinance has for this ticker."""
    rows = []
    for item in yf.Ticker(ticker).news:
        content = item.get("content") or {}   # "or {}" also covers content = None
        provider = content.get("provider") or {}
        rows.append({
            "ticker": ticker,
            "pub_date": content.get("pubDate"),
            "title": content.get("title"),
            "summary": content.get("summary"),
            "provider": provider.get("displayName"),
        })
    return rows


if __name__ == "__main__":
    test_run = "--test" in sys.argv

    tickers = pd.read_csv("data/processed/model_table.csv")["ticker"].tolist()
    if test_run:
        tickers = tickers[:5]

    rows = []
    failed = []
    for i, ticker in enumerate(tickers, start=1):
        try:
            found = get_headlines(ticker)
            rows.extend(found)
            if len(found) == 0:
                failed.append(ticker)
        except Exception as error:
            failed.append(ticker)
            print(f"  failed: {ticker} ({error})")
        if i % 50 == 0:
            print(f"{i} / {len(tickers)} done")
        time.sleep(0.5)

    headlines = pd.DataFrame(rows)
    missing_titles = headlines["title"].isna().sum()
    if missing_titles > 0:
        print("dropping headlines with no title:", missing_titles)
        headlines = headlines.dropna(subset=["title"])
    headlines["download_date"] = date.today().isoformat()
    print("headlines:", len(headlines), "| companies with none or failed:", len(failed), failed)

    if test_run:
        print(headlines[["ticker", "pub_date", "title"]])
    else:
        path = f"data/raw/headlines_{date.today().isoformat()}.csv"
        headlines.to_csv(path, index=False)
        print("saved", path)
