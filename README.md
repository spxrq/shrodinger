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
| Trades | 56 | 39 | 29 | 124 |
| Win Rate | 79% | 92% | 76% | 82% |
| Sharpe (ann.) | — | — | — | 1.12 |

## Quick Start

```bash
# Clone and install
git clone https://github.com/<your-username>/macro-volatility-overlay.git
cd macro-volatility-overlay
pip install -r requirements.txt

# Generate synthetic data
python generate_data.py

# Run backtest
python macro_vol_overlay.py

# Generate charts
python plot_results.py
```

## Why Synthetic Data?

We use synthetic data generated from first principles (GBM + GARCH spot dynamics, AR(1) IV dynamics) so that every component is theoretically grounded and every parameter choice is documented and defensible. This provides a controlled simulation environment where we can isolate and test the strategy logic without noise from market microstructure, data quality issues, or unexplained anomalies.

The framework is structured to accept real spot data as a production extension — simply replace the CSV files in `data/` with historical prices in the same format (`date`, `close` columns).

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
                    │  Spot Price Data  │  ← generate_data.py (GBM + GARCH)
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
