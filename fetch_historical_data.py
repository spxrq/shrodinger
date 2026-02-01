"""
fetch_historical_data.py
=========================
Fetches real historical daily price data from Yahoo Finance for backtesting.

This replaces the synthetic GBM/GARCH data with actual market data, providing:
- Real volatility dynamics and regime changes
- Actual correlations and tail events
- True IV/RV relationships observed in markets

Tickers used:
- KC=F:     Coffee C Futures (NYMEX)
- ^GSPC:    S&P 500 Index (as proxy for SPX futures)
- EURUSD=X: EUR/USD exchange rate

Usage:
    python fetch_historical_data.py

    # Or with custom date range:
    python fetch_historical_data.py --start 2020-01-01 --end 2025-01-01
"""

import os
import argparse
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf


# Ticker mapping for our three assets
TICKERS = {
    "KC": "KC=F",        # Coffee futures
    "SPX": "^GSPC",      # S&P 500 index
    "EURUSD": "EURUSD=X" # EUR/USD forex
}

# Alternative tickers if primary ones fail
FALLBACK_TICKERS = {
    "KC": ["KCK24.NYB", "JO"],  # Coffee ETN alternatives
    "SPX": ["SPY", "ES=F"],     # SPY ETF or E-mini futures
    "EURUSD": ["FXE"]           # Euro ETF
}


def fetch_data(ticker: str, start: str, end: str, asset_name: str) -> pd.DataFrame:
    """
    Fetch historical data from Yahoo Finance.

    Parameters:
        ticker: Yahoo Finance ticker symbol
        start: Start date (YYYY-MM-DD)
        end: End date (YYYY-MM-DD)
        asset_name: Name for logging purposes

    Returns:
        DataFrame with columns ['date', 'close']
    """
    print(f"Fetching {asset_name} ({ticker})...")

    try:
        data = yf.download(ticker, start=start, end=end, progress=False)

        if data.empty:
            raise ValueError(f"No data returned for {ticker}")

        # Handle multi-level columns from yfinance
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Extract date and close price
        df = pd.DataFrame({
            'date': data.index,
            'close': data['Close'].values
        })

        # Remove any NaN values
        df = df.dropna()

        # Ensure date is datetime
        df['date'] = pd.to_datetime(df['date'])

        print(f"  Retrieved {len(df)} days: {df['date'].min().date()} to {df['date'].max().date()}")
        print(f"  Price range: {df['close'].min():.4f} - {df['close'].max():.4f}")

        return df

    except Exception as e:
        print(f"  Error fetching {ticker}: {e}")
        return pd.DataFrame()


def fetch_with_fallback(asset: str, start: str, end: str) -> pd.DataFrame:
    """
    Try to fetch data using primary ticker, fall back to alternatives if needed.
    """
    # Try primary ticker first
    df = fetch_data(TICKERS[asset], start, end, asset)

    if not df.empty:
        return df

    # Try fallback tickers
    print(f"  Primary ticker failed, trying alternatives...")
    for fallback in FALLBACK_TICKERS.get(asset, []):
        df = fetch_data(fallback, start, end, f"{asset} (fallback: {fallback})")
        if not df.empty:
            return df

    print(f"  WARNING: Could not fetch data for {asset}")
    return pd.DataFrame()


def validate_data(df: pd.DataFrame, asset: str) -> bool:
    """
    Validate the fetched data for quality.
    """
    if df.empty:
        return False

    min_days = 252  # At least 1 year of data
    if len(df) < min_days:
        print(f"  WARNING: {asset} has only {len(df)} days (minimum {min_days} recommended)")
        return len(df) > 30  # Allow if at least 30 days

    # Check for excessive gaps
    df_sorted = df.sort_values('date')
    date_diffs = df_sorted['date'].diff().dt.days
    max_gap = date_diffs.max()

    if max_gap > 10:
        print(f"  WARNING: {asset} has a {max_gap}-day gap in data")

    # Check for zero or negative prices
    if (df['close'] <= 0).any():
        print(f"  ERROR: {asset} has zero or negative prices")
        return False

    return True


def compute_stats(df: pd.DataFrame, asset: str) -> dict:
    """
    Compute basic statistics for the fetched data.
    """
    if df.empty:
        return {}

    returns = df['close'].pct_change().dropna()

    stats = {
        'asset': asset,
        'n_days': len(df),
        'start_date': df['date'].min(),
        'end_date': df['date'].max(),
        'start_price': df['close'].iloc[0],
        'end_price': df['close'].iloc[-1],
        'min_price': df['close'].min(),
        'max_price': df['close'].max(),
        'total_return': (df['close'].iloc[-1] / df['close'].iloc[0] - 1) * 100,
        'annualized_vol': returns.std() * (252 ** 0.5) * 100,
        'max_daily_gain': returns.max() * 100,
        'max_daily_loss': returns.min() * 100,
    }

    return stats


def main():
    parser = argparse.ArgumentParser(description='Fetch historical market data for backtesting')
    parser.add_argument('--start', type=str, default='2020-01-01',
                        help='Start date (YYYY-MM-DD), default: 2020-01-01')
    parser.add_argument('--end', type=str, default=None,
                        help='End date (YYYY-MM-DD), default: today')
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output directory for CSV files, default: data')

    args = parser.parse_args()

    # Default end date to today
    if args.end is None:
        args.end = datetime.now().strftime('%Y-%m-%d')

    print("=" * 60)
    print("HISTORICAL DATA FETCHER")
    print(f"Period: {args.start} to {args.end}")
    print("=" * 60)

    # Create output directory if needed
    os.makedirs(args.output_dir, exist_ok=True)

    # Fetch data for each asset
    datasets = {}
    all_stats = []

    for asset in ['KC', 'SPX', 'EURUSD']:
        print(f"\n--- {asset} ---")
        df = fetch_with_fallback(asset, args.start, args.end)

        if validate_data(df, asset):
            datasets[asset] = df
            all_stats.append(compute_stats(df, asset))
        else:
            print(f"  Skipping {asset} due to validation failure")

    # Save data
    print("\n" + "=" * 60)
    print("SAVING DATA")
    print("=" * 60)

    for asset, df in datasets.items():
        filename = os.path.join(args.output_dir, f"{asset.lower()}.csv")
        df.to_csv(filename, index=False)
        print(f"  Saved: {filename} ({len(df)} rows)")

    # Print summary statistics
    if all_stats:
        print("\n" + "=" * 60)
        print("DATA SUMMARY")
        print("=" * 60)

        for stats in all_stats:
            print(f"\n{stats['asset']}:")
            print(f"  Period: {stats['start_date'].date()} to {stats['end_date'].date()} ({stats['n_days']} days)")
            print(f"  Price: {stats['start_price']:.4f} -> {stats['end_price']:.4f}")
            print(f"  Range: {stats['min_price']:.4f} - {stats['max_price']:.4f}")
            print(f"  Total Return: {stats['total_return']:+.1f}%")
            print(f"  Annualized Vol: {stats['annualized_vol']:.1f}%")
            print(f"  Max Daily Move: {stats['max_daily_gain']:+.1f}% / {stats['max_daily_loss']:.1f}%")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"\nData saved to {args.output_dir}/")
    print("Run the backtest with: python macro_vol_overlay.py")

    return datasets


if __name__ == "__main__":
    main()
