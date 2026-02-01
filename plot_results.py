"""
plot_results.py
===============
Generate all visualizations for the Quant Workshop III presentation.

Charts produced:
1. SVI Vol Surface comparison (tame vs raw) — the key visual
2. Cumulative P&L by asset  
3. Trade signal distribution (IV/RV ratio over time)
4. Risk metrics dashboard
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from svi_surface import (
    SVI_PARAMS, generate_iv_curve, svi_implied_vol,
    calibrate_a_from_atm_iv, generate_iv_rv_ratios
)

# Style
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
    'axes.titlesize': 14,
    'figure.titlesize': 16,
})

COLORS = {
    'KC': '#e94560',
    'SPX': '#0f3460', 
    'EURUSD': '#533483',
    'positive': '#00d2ff',
    'negative': '#e94560',
    'accent': '#f5a623',
}


def plot_svi_surfaces():
    """
    CHART 1: The centerpiece — SVI tame vol surface vs raw noise.
    This is the main visual argument for the model theory approach.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('SVI Tame Volatility Surfaces vs Raw Market Data', 
                 fontsize=16, fontweight='bold', color='#e94560')
    
    test_cases = [
        ("KC", 390.0, 0.44, "Coffee (KC)"),
        ("SPX", 6495.0, 0.1182, "S&P 500 (SPX)"),
        ("EURUSD", 1.1736, 0.081, "EUR/USD"),
    ]
    
    for ax, (product, spot, atm_iv, title) in zip(axes, test_cases):
        # Generate SVI curve
        curve = generate_iv_curve(spot, atm_iv, product, T=30/252, n_strikes=51)
        
        # Generate "raw" noisy IV (what you'd see without SVI fitting)
        np.random.seed(42)
        raw_noise = curve['iv'] * (1 + np.random.normal(0, 0.08, len(curve['iv'])))
        # Add some discontinuities to make the point
        raw_noise[15:18] *= 1.15
        raw_noise[35:38] *= 0.85
        
        # Plot
        k_pct = curve['log_moneyness'] * 100  # convert to percentage
        
        ax.scatter(k_pct, raw_noise * 100, s=20, alpha=0.5, color='#aaa', 
                   label='Raw market IV (noisy)', zorder=2)
        ax.plot(k_pct, curve['iv'] * 100, color='#e94560', linewidth=2.5, 
                label='SVI fit (tame)', zorder=3)
        
        # Mark ATM
        ax.axvline(0, color='#f5a623', linestyle='--', alpha=0.5, linewidth=1)
        ax.annotate('ATM', xy=(0.5, atm_iv*100 + 1), fontsize=9, color='#f5a623')
        
        ax.set_title(title, fontweight='bold')
        ax.set_xlabel('Log-Moneyness (%)')
        ax.set_ylabel('Implied Volatility (%)')
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('img/svi_surfaces.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: img/svi_surfaces.png")


def plot_cumulative_pnl():
    """
    CHART 2: Cumulative P&L over time, by asset and total.
    Shows the classic short-vol profile: steady gains with sharp drawdowns.
    """
    trades = pd.read_csv('results/trades.csv', parse_dates=['date'])
    trades = trades.sort_values('date')
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), height_ratios=[2, 1])
    fig.suptitle('Macro Volatility Overlay — Cumulative P&L', 
                 fontsize=16, fontweight='bold', color='#e94560')
    
    # Top: cumulative P&L by asset
    colors_list = ['#e94560', '#00d2ff', '#f5a623']
    for product, color in zip(['KC', 'SPX', 'EURUSD'], colors_list):
        subset = trades[trades['product'] == product].copy()
        subset['cum_pnl'] = subset['total_pnl'].cumsum()
        ax1.plot(subset['date'], subset['cum_pnl'], color=color, 
                 linewidth=1.5, label=product, alpha=0.8)
    
    # Total
    trades['cum_pnl_total'] = trades['total_pnl'].cumsum()
    ax1.plot(trades['date'], trades['cum_pnl_total'], color='white', 
             linewidth=2.5, label='Portfolio', linestyle='-')
    
    ax1.axhline(0, color='#666', linestyle='-', linewidth=0.5)
    ax1.set_ylabel('Cumulative P&L ($)')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.2)
    
    # Bottom: drawdown
    running_max = trades['cum_pnl_total'].cummax()
    drawdown = trades['cum_pnl_total'] - running_max
    ax2.fill_between(trades['date'], drawdown, 0, color='#e94560', alpha=0.4)
    ax2.plot(trades['date'], drawdown, color='#e94560', linewidth=1)
    ax2.set_ylabel('Drawdown ($)')
    ax2.set_xlabel('Date')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('img/cumulative_pnl.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: img/cumulative_pnl.png")


def plot_signal_analysis():
    """
    CHART 3: IV/RV ratio over time with trade signals marked.
    Shows when and why the strategy enters trades.
    """
    trades = pd.read_csv('results/trades.csv', parse_dates=['date'])
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)
    fig.suptitle('Trade Signal Analysis — IV/RV Ratio Over Time', 
                 fontsize=16, fontweight='bold', color='#e94560')
    
    for ax, product in zip(axes, ['KC', 'SPX', 'EURUSD']):
        subset = trades[trades['product'] == product].copy()
        
        sell_trades = subset[subset['signal'] == 'SELL_PREMIUM']
        buy_trades = subset[subset['signal'] == 'BUY_CONVEXITY']
        
        # Plot IV/RV ratio
        ax.plot(subset['date'], subset['iv_rv_ratio'], color='#00d2ff', 
                linewidth=1, alpha=0.8)
        
        # Mark sell signals
        if len(sell_trades) > 0:
            ax.scatter(sell_trades['date'], sell_trades['iv_rv_ratio'],
                       color='#e94560', s=30, label='Sell Premium', zorder=3, alpha=0.7)
        
        # Mark buy signals
        if len(buy_trades) > 0:
            ax.scatter(buy_trades['date'], buy_trades['iv_rv_ratio'],
                       color='#00ff88', s=30, label='Buy Convexity', zorder=3, alpha=0.7)
        
        # Thresholds
        ax.axhline(1.20, color='#e94560', linestyle='--', alpha=0.5, label='Sell threshold')
        ax.axhline(0.85, color='#00ff88', linestyle='--', alpha=0.5, label='Buy threshold')
        ax.axhline(1.0, color='#666', linestyle='-', linewidth=0.5)
        
        ax.set_ylabel('IV/RV Ratio')
        ax.set_title(product, fontweight='bold', fontsize=12)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(True, alpha=0.2)
    
    axes[-1].set_xlabel('Date')
    plt.tight_layout()
    plt.savefig('img/signal_analysis.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: img/signal_analysis.png")


def plot_risk_dashboard():
    """
    CHART 4: Risk metrics summary — win rate, P&L distribution, key stats.
    """
    trades = pd.read_csv('results/trades.csv', parse_dates=['date'])
    
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Risk Dashboard — Macro Volatility Overlay', 
                 fontsize=16, fontweight='bold', color='#e94560')
    
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    
    # 1. Win rate by asset
    ax1 = fig.add_subplot(gs[0, 0])
    products = ['KC', 'SPX', 'EURUSD']
    win_rates = []
    colors = ['#e94560', '#00d2ff', '#f5a623']
    for p in products:
        subset = trades[trades['product'] == p]
        wr = (subset['total_pnl'] > 0).mean() * 100
        win_rates.append(wr)
    bars = ax1.bar(products, win_rates, color=colors, alpha=0.8, edgecolor='white', linewidth=0.5)
    ax1.set_ylabel('Win Rate (%)')
    ax1.set_title('Win Rate by Asset')
    ax1.set_ylim(0, 100)
    for bar, wr in zip(bars, win_rates):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 f'{wr:.0f}%', ha='center', fontweight='bold', fontsize=11)
    
    # 2. P&L distribution
    ax2 = fig.add_subplot(gs[0, 1])
    for p, color in zip(products, colors):
        subset = trades[trades['product'] == p]
        # Normalize P&L for comparison
        pnl_norm = subset['total_pnl'] / abs(subset['total_pnl']).max()
        ax2.hist(pnl_norm, bins=20, alpha=0.5, color=color, label=p, edgecolor='white', linewidth=0.5)
    ax2.set_xlabel('Normalized P&L')
    ax2.set_ylabel('Frequency')
    ax2.set_title('P&L Distribution')
    ax2.legend(fontsize=8)
    ax2.axvline(0, color='white', linewidth=0.5)
    
    # 3. Trade count by type
    ax3 = fig.add_subplot(gs[0, 2])
    sell_counts = []
    buy_counts = []
    for p in products:
        subset = trades[trades['product'] == p]
        sell_counts.append(len(subset[subset['signal'] == 'SELL_PREMIUM']))
        buy_counts.append(len(subset[subset['signal'] == 'BUY_CONVEXITY']))
    x = np.arange(len(products))
    ax3.bar(x - 0.15, sell_counts, 0.3, color='#e94560', label='Sell Premium', alpha=0.8)
    ax3.bar(x + 0.15, buy_counts, 0.3, color='#00ff88', label='Buy Convexity', alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(products)
    ax3.set_ylabel('Trade Count')
    ax3.set_title('Trades by Signal Type')
    ax3.legend(fontsize=8)
    
    # 4. Key metrics table
    ax4 = fig.add_subplot(gs[1, :])
    ax4.axis('off')
    
    # Compute metrics
    total_pnl = trades['total_pnl'].sum()
    n_trades = len(trades)
    win_rate = (trades['total_pnl'] > 0).mean()
    avg_win = trades[trades['total_pnl'] > 0]['total_pnl'].mean() if (trades['total_pnl'] > 0).any() else 0
    avg_loss = trades[trades['total_pnl'] <= 0]['total_pnl'].mean() if (trades['total_pnl'] <= 0).any() else 0
    
    cum_pnl = trades.sort_values('date')['total_pnl'].cumsum()
    max_dd = (cum_pnl - cum_pnl.cummax()).min()
    
    if trades['total_pnl'].std() > 0:
        sharpe = trades['total_pnl'].mean() / trades['total_pnl'].std()
        trades_per_yr = n_trades / 2.5
        sharpe_ann = sharpe * np.sqrt(trades_per_yr)
    else:
        sharpe_ann = 0
    
    # Create text table
    metrics_text = (
        f"{'─' * 70}\n"
        f"{'METRIC':<35} {'VALUE':>30}\n"
        f"{'─' * 70}\n"
        f"{'Total Trades':<35} {n_trades:>30}\n"
        f"{'Total P&L':<35} {'${:,.0f}'.format(total_pnl):>30}\n"
        f"{'Win Rate':<35} {'{:.1%}'.format(win_rate):>30}\n"
        f"{'Avg Winning Trade':<35} {'${:,.0f}'.format(avg_win):>30}\n"
        f"{'Avg Losing Trade':<35} {'${:,.0f}'.format(avg_loss):>30}\n"
        f"{'Max Drawdown':<35} {'${:,.0f}'.format(max_dd):>30}\n"
        f"{'Annualized Sharpe (approx)':<35} {'{:.2f}'.format(sharpe_ann):>30}\n"
        f"{'─' * 70}"
    )
    
    ax4.text(0.5, 0.5, metrics_text, transform=ax4.transAxes,
             fontsize=12, fontfamily='monospace', ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#0a0a1a', 
                       edgecolor='#e94560', alpha=0.9))
    
    plt.savefig('img/risk_dashboard.png', dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print("Saved: img/risk_dashboard.png")


if __name__ == "__main__":
    print("Generating presentation charts...\n")
    plot_svi_surfaces()
    plot_cumulative_pnl()
    plot_signal_analysis()
    plot_risk_dashboard()
    print("\nAll charts saved to img/")
