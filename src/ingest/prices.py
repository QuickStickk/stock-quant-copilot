from pathlib import Path

import polars as pl
import yfinance as yf

RAW_DIR = Path("data/raw")
STARTER_TICKERS = [
    "SPY",  # Benchmark
    # Tech & Semis
    "AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "AVGO",
    # Financials
    "JPM", "V", "MA", "BAC", "GS",
    # Healthcare
    "UNH", "LLY", "JNJ", "ABBV", "MRK",
    # Consumer
    "COST", "WMT", "PG", "KO", "HD",
    # Industrials & Defense
    "CAT", "DE", "HON", "UNP", "LMT",
    # Energy & Materials
    "XOM", "CVX", "COP", "SLB", "SHW",
    # Utilities, Comm & REITs
    "NEE", "SO", "NFLX", "AMT",
]


def fetch_daily_prices(tickers: list[str], start_date: str = "2018-01-01") -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pl.DataFrame] = []

    for ticker in tickers:
        print(f"Downloading {ticker}...")
        df_pd = yf.Ticker(ticker).history(start=start_date, auto_adjust=False)
        if df_pd.empty:
            print(f"Warning: No data returned for {ticker}")
            continue

        df = pl.from_pandas(df_pd.reset_index()).select([
            pl.col("Date").dt.date().alias("date"),
            pl.lit(ticker).alias("ticker"),
            pl.col("Open").cast(pl.Float64).alias("open"),
            pl.col("High").cast(pl.Float64).alias("high"),
            pl.col("Low").cast(pl.Float64).alias("low"),
            pl.col("Close").cast(pl.Float64).alias("close"),
            pl.col("Adj Close").cast(pl.Float64).alias("adj_close"),
            pl.col("Volume").cast(pl.Int64).alias("volume"),
        ])
        frames.append(df)

    combined = pl.concat(frames).sort(["ticker", "date"])
    out_path = RAW_DIR / "daily_prices.parquet"
    combined.write_parquet(out_path)

    print(f"\nSuccess! Saved {len(combined):,} rows to {out_path}")
    print(combined.tail(5))
    return out_path


if __name__ == "__main__":
    fetch_daily_prices(STARTER_TICKERS)
