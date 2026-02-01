# Macro Volatility Overlay Strategy

A Python backtest for a macro volatility overlay strategy across Coffee (KC), S&P 500 (SPX), and EUR/USD futures options. Built for the Quant Workshop III — Prometheus Capital × Amsterdam Investment Club.

![SVI Volatility Surfaces](img/svi_surfaces.png)

## Strategy

The strategy harvests the **volatility risk premium** — the empirical observation that implied volatility systematically exceeds realized volatility. We sell iron condors when options are expensive (IV/RV > 1.20) and buy straddles when options are cheap (IV/RV < 0.85), using **SVI-fitted tame volatility surfaces** to ensure arbitrage-free pricing and stable Greeks.

**Key features:**
- SVI parameterization for smooth, o-minimal vol surfaces across strikes
- Black 76 pricing for futures options
- Mean-reverting AR(1) IV dynamics (replaces random noise)
- Volatility-scaled wing placement for iron condors
- Realistic execution delay (40–120 min) and bid-ask slippage (0.1%)
- Full P&L at expiry (premium collected vs option payoff)

## Results

![Cumulative P&L](img/cumulative_pnl.png)

![Risk Dashboard](img/risk_dashboard.png)

| Metric | KC | SPX | EUR/USD | Portfolio |
|---|---|---|---|---|
| Trades | 89 | 82 | 27 | 198 |
| Win Rate | 83% | 92% | 89% | 87% |
| Sharpe (ann.) | — | — | — | 0.96 |

## Quick Start

```bash
# Clone and install
git clone https://github.com/<your-username>/macro-volatility-overlay.git
cd macro-volatility-overlay
pip install -r requirements.txt

# Generate synthetic data (or use yfinance, see below)
python generate_data.py

# Run backtest
python macro_vol_overlay.py

# Generate charts
python plot_results.py
```

### Using Real Market Data (Optional)

Replace the synthetic data with real spot prices via yfinance:

```python
import yfinance as yf

yf.download("KC=F", start="2023-01-01", end="2025-09-01")[['Close']].to_csv("data/kc.csv", index_label='date')
yf.download("^GSPC", start="2023-01-01", end="2025-09-01")[['Close']].to_csv("data/spx.csv", index_label='date')
yf.download("EURUSD=X", start="2023-01-01", end="2025-09-01")[['Close']].to_csv("data/eurusd.csv", index_label='date')
```

> **Note:** Rename the `Close` column to `close` (lowercase) after download, or adjust the code accordingly.

## Project Structure

```
macro-volatility-overlay/
├── README.md                  # This file
├── DOCUMENTATION.md           # Full technical documentation (~5,000 words)
├── requirements.txt           # Python dependencies
├── .gitignore
├── svi_surface.py             # SVI vol surface engine (core)
├── macro_vol_overlay.py       # Backtest engine
├── generate_data.py           # Synthetic data generation (GBM + GARCH)
├── plot_results.py            # Presentation visualizations
├── data/                      # Spot price CSVs (generated or downloaded)
│   ├── kc.csv
│   ├── spx.csv
│   └── eurusd.csv
├── results/                   # Backtest output
│   └── trades.csv
└── img/                       # Charts for README and presentation
    ├── svi_surfaces.png
    ├── cumulative_pnl.png
    ├── signal_analysis.png
    └── risk_dashboard.png
```

## Architecture

```
                    ┌──────────────────┐
                    │  Spot Price Data  │  ← yfinance or generate_data.py
                    └────────┬─────────┘
                             │
                    ┌────────▼─────────┐
                    │  Realized Vol     │  ← 30-day trailing log returns
                    └────────┬─────────┘
                             │
               ┌─────────────▼──────────────┐
               │  ATM IV = RV × AR(1) ratio  │  ← mean-reverting IV dynamics
               └─────────────┬──────────────┘
                             │
                    ┌────────▼─────────┐
                    │  SVI Surface      │  ← tame, arbitrage-free
                    │  w(k) = a + b[…] │     strike-specific IVs
                    └────────┬─────────┘
                             │
              ┌──────────────▼───────────────┐
              │  Signal: IV/RV > 1.20? < 0.85? │
              └──────┬──────────────┬────────┘
                     │              │
            ┌────────▼──────┐ ┌────▼───────────┐
            │ Iron Condor   │ │ Long Straddle  │
            │ (sell premium)│ │ (buy convexity)│
            └────────┬──────┘ └────┬───────────┘
                     │              │
              ┌──────▼──────────────▼──────┐
              │  Black 76 pricing per leg   │  ← strike-specific IV from SVI
              │  + Greeks (δ, γ, ν, θ)     │
              └──────────────┬─────────────┘
                             │
              ┌──────────────▼──────────────┐
              │  Execution: delay + slippage │
              └──────────────┬──────────────┘
                             │
              ┌──────────────▼──────────────┐
              │  Expiry P&L: premium ± payoff│
              └─────────────────────────────┘
```

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md) for the complete technical writeup covering:
- Mathematical derivations (SVI, Black 76, AR(1) dynamics)
- Every design decision and why it was made
- Calibration iterations (e.g., why SPX `b` was reduced from 0.20 to 0.04)
- Known limitations and next steps

## Theoretical Background

This project implements concepts from the Quant Workshop series:

- **Model Theory / O-Minimality**: SVI surfaces are definable in o-minimal structures, guaranteeing tame (non-oscillatory, finite) behavior
- **Black 76**: Standard futures option pricing (no discounting, carry embedded in futures price)
- **Volatility Risk Premium**: The systematic overpricing of options due to risk aversion and structural demand for protection
- **Arbitrage-Free Surfaces**: SVI structurally satisfies butterfly arbitrage conditions (∂²w/∂k² > 0) and wing constraints

## License

This project is for educational purposes as part of the Quant Workshop III certification.
