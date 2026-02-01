"""
plot_assumptions.py
===================
Visualize the assumed parameters driving the simulation.

This figure explains the three key assumption layers:
1. GARCH(1,1) volatility dynamics - how RV evolves with clustering
2. AR(1) IV/RV ratio dynamics - how the volatility risk premium evolves
3. SVI smile parameterization - how the vol surface shape varies with regime

The goal is to make our simulation assumptions transparent and defensible.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from math import sqrt

from svi_surface import (
    SVI_PARAMS, generate_iv_rv_ratios, generate_iv_curve,
    calibrate_a_from_atm_iv, svi_implied_vol
)

# Match plot_results.py styling
plt.rcParams.update({
    'figure.facecolor': '#1a1a2e',
    'axes.facecolor': '#16213e',
    'axes.edgecolor': '#e94560',
    'axes.labelcolor': '#eee',
    'text.color': '#eee',
    'xtick.color': '#aaa',
    'ytick.color': '#aaa',
    'grid.color': '#333',
    'grid.alpha': 0.3,
    'font.size': 11,
    'axes.titlesize': 13,
    'figure.titlesize': 16,
})

# Asset colors matching plot_results.py
COLORS = {
    'KC': '#e94560',      # pink/red
    'SPX': '#00d2ff',     # cyan
    'EURUSD': '#f5a623',  # gold
}

# GARCH parameters from generate_data.py
GARCH_PARAMS = {
    'KC': {'sigma_base': 0.30, 'alpha': 0.10, 'beta': 0.85},
    'SPX': {'sigma_base': 0.105, 'alpha': 0.08, 'beta': 0.88},
    'EURUSD': {'sigma_base': 0.05, 'alpha': 0.06, 'beta': 0.90},
}

# Thresholds from macro_vol_overlay.py
IV_RV_SELL_THRESHOLD = 1.20
IV_RV_BUY_THRESHOLD = 0.85


def compute_realized_vol(prices, window=30):
    """Compute rolling annualized realized volatility."""
    log_returns = np.log(prices[1:] / prices[:-1])
    # Pad with NaN for alignment
    rv = np.full(len(prices), np.nan)
    for i in range(window, len(prices)):
        rv[i] = np.std(log_returns[i-window:i], ddof=0) * sqrt(252)
    return rv


def generate_garch_prices(n_days, sigma_base, alpha, beta, seed=42):
    """Generate price path with GARCH(1,1) volatility clustering."""
    np.random.seed(seed)
    dt = 1.0 / 252

    # Long-run daily variance
    long_run_var = (sigma_base ** 2) * dt
    omega = long_run_var * (1 - alpha - beta)

    prices = np.zeros(n_days)
    prices[0] = 100.0  # Normalized starting price

    var_t = long_run_var

    for i in range(1, n_days):
        z = np.random.normal()
        sigma_daily = sqrt(var_t)
        ret = sigma_daily * z
        prices[i] = prices[i-1] * np.exp(ret)
        var_t = omega + alpha * ret**2 + beta * var_t

    return prices


def plot_assumptions():
    """Generate the 3x3 assumptions visualization."""
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle('Simulation Assumptions — Volatility Dynamics & SVI Parameterization',
                 fontsize=18, fontweight='bold', color='#e94560', y=0.98)

    n_days = 680
    products = ['KC', 'SPX', 'EURUSD']

    # ============================================================
    # ROW 1: GARCH Volatility Dynamics
    # ============================================================
    for col, product in enumerate(products):
        ax = axes[0, col]
        params = GARCH_PARAMS[product]
        color = COLORS[product]

        # Generate prices and compute RV
        prices = generate_garch_prices(
            n_days,
            params['sigma_base'],
            params['alpha'],
            params['beta'],
            seed=42 + col
        )
        rv = compute_realized_vol(prices, window=30)

        # Plot realized vol
        days = np.arange(n_days)
        ax.plot(days, rv * 100, color=color, linewidth=1.2, alpha=0.9)

        # Add horizontal line at long-run mean
        ax.axhline(params['sigma_base'] * 100, color='white', linestyle='--',
                   linewidth=1.5, alpha=0.7, label=f"Long-run: {params['sigma_base']*100:.1f}%")

        # Formatting
        ax.set_title(f"{product} — GARCH(1,1): α={params['alpha']}, β={params['beta']}",
                     fontweight='bold', fontsize=12)
        ax.set_ylabel('Annualized Volatility (%)')
        if col == 1:
            ax.set_xlabel('')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0, n_days)

        # Set y-limits based on asset
        if product == 'KC':
            ax.set_ylim(10, 60)
        elif product == 'SPX':
            ax.set_ylim(3, 25)
        else:
            ax.set_ylim(2, 12)

    # ============================================================
    # ROW 2: AR(1) IV/RV Ratio Dynamics
    # ============================================================
    for col, product in enumerate(products):
        ax = axes[1, col]
        color = COLORS[product]
        params = SVI_PARAMS[product]

        # Generate IV/RV ratios
        ratios = generate_iv_rv_ratios(n_days, product, seed=42)
        days = np.arange(n_days)

        # Shade sell zone (above 1.20) and buy zone (below 0.85)
        ax.fill_between(days, IV_RV_SELL_THRESHOLD, 2.0,
                        color='#e94560', alpha=0.15, label='Sell zone')
        ax.fill_between(days, 0.5, IV_RV_BUY_THRESHOLD,
                        color='#00ff88', alpha=0.15, label='Buy zone')

        # Plot ratio time series
        ax.plot(days, ratios, color=color, linewidth=1.0, alpha=0.9)

        # Add threshold lines
        ax.axhline(params['mu_ratio'], color='white', linestyle='--',
                   linewidth=1.5, alpha=0.7, label=f"μ = {params['mu_ratio']}")
        ax.axhline(IV_RV_SELL_THRESHOLD, color='#e94560', linestyle='-',
                   linewidth=1, alpha=0.8)
        ax.axhline(IV_RV_BUY_THRESHOLD, color='#00ff88', linestyle='-',
                   linewidth=1, alpha=0.8)
        ax.axhline(1.0, color='#666', linestyle='-', linewidth=0.5)

        # Formatting
        ax.set_title(f"{product} — AR(1): μ={params['mu_ratio']}, φ={params['phi_ratio']}, σ={params['shock_std']}",
                     fontweight='bold', fontsize=12)
        ax.set_ylabel('IV/RV Ratio')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.set_xlim(0, n_days)
        ax.set_ylim(0.6, 1.8)

    # ============================================================
    # ROW 3: SVI Smile at Different Vol Regimes
    # ============================================================
    for col, product in enumerate(products):
        ax = axes[2, col]
        color = COLORS[product]
        params = SVI_PARAMS[product]

        # Get base volatility for this asset
        base_vol = GARCH_PARAMS[product]['sigma_base']

        # Define three regimes based on percentiles of typical RV range
        # Low vol: 10th percentile (~70% of base)
        # Normal vol: 50th percentile (~100% of base)
        # High vol: 90th percentile (~150% of base)
        regimes = {
            'Low vol (10th %ile)': base_vol * 0.70,
            'Normal vol (50th %ile)': base_vol * 1.00,
            'High vol (90th %ile)': base_vol * 1.50,
        }

        linestyles = ['-', '--', ':']
        linewidths = [2.0, 1.8, 1.5]
        alphas = [0.6, 0.8, 1.0]

        # Generate log-moneyness range
        k_range = np.linspace(-0.15, 0.15, 51)
        T = 30 / 252  # 30-day options

        for (label, atm_iv), ls, lw, alpha in zip(regimes.items(), linestyles, linewidths, alphas):
            # Calibrate 'a' for this ATM IV level
            a = calibrate_a_from_atm_iv(atm_iv, T, params['b'], params['rho'],
                                         params['m'], params['sigma'])

            # Compute IV curve
            ivs = svi_implied_vol(k_range, a, params['b'], params['rho'],
                                  params['m'], params['sigma'], T)

            ax.plot(k_range * 100, ivs * 100, color=color, linestyle=ls,
                    linewidth=lw, alpha=alpha, label=label)

        # Mark ATM
        ax.axvline(0, color='#f5a623', linestyle='--', alpha=0.4, linewidth=1)

        # Formatting
        ax.set_title(f"{product} — SVI: b={params['b']}, ρ={params['rho']}, σ={params['sigma']}",
                     fontweight='bold', fontsize=12)
        ax.set_xlabel('Log-Moneyness (%)')
        ax.set_ylabel('Implied Volatility (%)')
        ax.legend(loc='upper right', fontsize=9)
        ax.grid(True, alpha=0.2)
        ax.set_xlim(-15, 15)

    # Add row labels on the left side
    row_labels = [
        'Row 1: GARCH Volatility Clustering',
        'Row 2: AR(1) IV/RV Ratio Dynamics',
        'Row 3: SVI Smile by Vol Regime'
    ]
    for i, label in enumerate(row_labels):
        fig.text(0.02, 0.83 - i * 0.30, label, fontsize=11, fontweight='bold',
                 color='#aaa', rotation=90, va='center')

    plt.tight_layout(rect=[0.03, 0.02, 1, 0.96])
    plt.savefig('img/assumed_parameters.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: img/assumed_parameters.png")


if __name__ == "__main__":
    print("Generating assumptions visualization...\n")
    plot_assumptions()
    print("\nDone!")
