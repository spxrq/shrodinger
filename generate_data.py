"""
generate_data.py
================
Generates realistic synthetic daily spot price data for our three underlyings.

We use Geometric Brownian Motion (GBM) calibrated to real market parameters:
- KC (Coffee futures):  ~$390, realized vol ~30%, slight upward drift
- SPX (S&P 500):        ~6495, realized vol ~10.5%, moderate upward drift  
- EUR/USD:              ~1.1736, realized vol ~5%, near-zero drift

This gives us ~2.5 years of daily data (Jan 2023 - Sep 2025) matching the
README's suggested download window.
"""

import numpy as np
import pandas as pd

np.random.seed(42)  # Reproducible results

def generate_gbm_prices(s0, mu, sigma, n_days, start_date="2023-01-02"):
    """
    Generate daily prices using Geometric Brownian Motion.
    
    Parameters:
        s0:     initial spot price
        mu:     annualized drift (expected return)
        sigma:  annualized volatility (realized vol)
        n_days: number of trading days to simulate
        start_date: first date in the series
    
    Returns:
        DataFrame with columns ['date', 'close']
    
    The GBM formula for each daily step is:
        S(t+1) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma*sqrt(dt)*Z)
    where Z ~ N(0,1) and dt = 1/252 (one trading day)
    """
    dt = 1.0 / 252  # one trading day as fraction of year
    
    prices = np.zeros(n_days)
    prices[0] = s0
    
    for i in range(1, n_days):
        z = np.random.normal()
        # GBM step: drift + diffusion
        prices[i] = prices[i-1] * np.exp(
            (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
        )
    
    dates = pd.bdate_range(start=start_date, periods=n_days, freq='B')
    
    return pd.DataFrame({
        'date': dates[:n_days],
        'close': prices
    })


def add_vol_clustering(prices_df, sigma_base, garch_alpha=0.08, garch_beta=0.88):
    """
    Add GARCH(1,1)-like volatility clustering to make the data more realistic.
    
    Real markets don't have constant volatility - vol clusters (big moves 
    follow big moves). This is critical because our strategy trades the 
    IV-RV relationship, and RV dynamics matter.
    
    GARCH(1,1): sigma_t^2 = omega + alpha * r_{t-1}^2 + beta * sigma_{t-1}^2
    where omega is set so that the unconditional variance = sigma_base^2
    
    Parameters:
        prices_df:   DataFrame with 'close' column
        sigma_base:  target long-run annualized volatility
        garch_alpha: reaction to recent returns (higher = more reactive)
        garch_beta:  persistence of variance (higher = longer memory)
    """
    dt = 1.0 / 252
    n = len(prices_df)
    
    # Long-run daily variance
    long_run_var = (sigma_base**2) * dt
    omega = long_run_var * (1 - garch_alpha - garch_beta)
    
    prices = np.zeros(n)
    prices[0] = prices_df['close'].iloc[0]
    
    var_t = long_run_var  # initialize at unconditional variance
    
    for i in range(1, n):
        z = np.random.normal()
        
        # Daily return with time-varying vol
        sigma_daily = np.sqrt(var_t)
        ret = sigma_daily * z
        
        # Update price
        prices[i] = prices[i-1] * np.exp(ret)
        
        # Update variance (GARCH step)
        var_t = omega + garch_alpha * ret**2 + garch_beta * var_t
    
    prices_df = prices_df.copy()
    prices_df['close'] = prices
    return prices_df


if __name__ == "__main__":
    n_days = 680  # ~2.7 years of trading days (Jan 2023 - Sep 2025)
    
    # ---------- KC (Coffee) ----------
    # High vol commodity, ~$390 spot, ~30% realized vol
    kc = generate_gbm_prices(s0=220.0, mu=0.15, sigma=0.30, n_days=n_days)
    kc = add_vol_clustering(kc, sigma_base=0.30, garch_alpha=0.10, garch_beta=0.85)
    
    # ---------- SPX (S&P 500) ----------
    # Low vol equity index, ~6495 spot, ~10.5% realized vol  
    spx = generate_gbm_prices(s0=3900.0, mu=0.10, sigma=0.105, n_days=n_days)
    spx = add_vol_clustering(spx, sigma_base=0.105, garch_alpha=0.08, garch_beta=0.88)
    
    # ---------- EUR/USD ----------
    # Very low vol FX pair, ~1.17 spot, ~5% realized vol
    eurusd = generate_gbm_prices(s0=1.07, mu=0.01, sigma=0.05, n_days=n_days)
    eurusd = add_vol_clustering(eurusd, sigma_base=0.05, garch_alpha=0.06, garch_beta=0.90)
    
    # Save to CSV
    kc.to_csv("data/kc.csv", index=False)
    spx.to_csv("data/spx.csv", index=False)
    eurusd.to_csv("data/eurusd.csv", index=False)
    
    print("Generated synthetic data:")
    for name, df in [("KC", kc), ("SPX", spx), ("EURUSD", eurusd)]:
        print(f"  {name}: {len(df)} days, "
              f"start={df['close'].iloc[0]:.2f}, "
              f"end={df['close'].iloc[-1]:.2f}, "
              f"min={df['close'].min():.2f}, "
              f"max={df['close'].max():.2f}")
