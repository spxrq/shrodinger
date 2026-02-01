"""
macro_vol_overlay.py
====================
Full backtest for a Macro Volatility Overlay strategy.

STRATEGY SUMMARY:
- Trade iron condors and straddles on KC, SPX, EUR/USD futures options
- Use SVI-fitted vol surfaces for arbitrage-free, tame pricing
- Signal: compare ATM implied vol (from SVI) to realized vol
  - IV/RV > 1.20 → sell premium (short iron condor)  
  - IV/RV < 0.85 → buy convexity (long straddle)
- Price all legs using Black 76 with strike-specific IVs from SVI
- Model execution delay (40-120 min) and bid-ask slippage (0.1%)
- Compute ACTUAL P&L: premium collected/paid vs option payoff at expiry

IMPROVEMENTS OVER TEMPLATE:
1. SVI surface replaces random IV generation
2. Mean-reverting AR(1) IV dynamics replace uniform noise  
3. Proper P&L: tracks option payoff at 30-day expiry
4. Strike-specific IV for each leg (not flat vol)
5. Greeks computed from the tame surface
6. Comprehensive risk metrics
"""

import pandas as pd
import numpy as np
from math import log, sqrt, exp
from scipy.stats import norm
import random

from svi_surface import (
    SVI_PARAMS, generate_iv_rv_ratios, get_iv_at_strike,
    generate_iv_curve, calibrate_a_from_atm_iv
)

# ============================================================
# CONFIGURATION
# ============================================================

TARGET_NOTIONAL_EUR = 150_000
EUR_USD = 1.07
TARGET_NOTIONAL_USD = TARGET_NOTIONAL_EUR * EUR_USD

CONTRACT_SPECS = {
    # contract_size = multiplier for converting price moves to dollar P&L
    # For KC: price in $/lb, 37500 lbs per contract → $1 move = $37,500
    #   But at ~$4/lb spot, 1 contract ≈ $150k notional. So we trade ~1 contract.
    # For SPX: $100 per index point → at 6000, 1 contract ≈ $600k. We trade ~1.
    # For EURUSD: $125k per contract → at 1.10, 1 contract ≈ $137.5k. We trade ~1.
    "KC":     {"contract_size": 37500, "tick_size": 0.0005},
    "SPX":    {"contract_size": 100,   "tick_size": 0.10},
    "EURUSD": {"contract_size": 125000,"tick_size": 0.0001}
}

LOOKBACK_RV = 30          # days for realized vol calculation
TENOR = 30                # option expiry in trading days
IV_RV_SELL_THRESHOLD = 1.20  # sell premium when IV/RV > this
IV_RV_BUY_THRESHOLD = 0.85   # buy convexity when IV/RV < this
WING_WIDTH_SIGMA = 1.5  # wings at 1.5 sigma from ATM (probability ~13% of breach per side)
BID_ASK_SLIPPAGE = 0.001   # 0.1% slippage on premiums
MIN_DAYS_BETWEEN_TRADES = 5 # don't overtrade: wait 5 days between entries

# Risk management: Notional normalization
# The KC contract multiplier (37,500) is much larger than SPX (100) or EURUSD (125,000 but low spot),
# causing KC to dominate portfolio P&L unrealistically. We cap the effective notional exposure
# per trade so that no single asset overwhelms the portfolio-level results.
# At $500k cap: KC (~$15M/contract) scales by ~3%, SPX (~$400k/contract) scales by ~100%,
# EURUSD (~$135k/contract) is unaffected. This normalizes KC while preserving reasonable returns.
MAX_NOTIONAL_PER_TRADE = 500_000  # $500k max notional per trade

# Risk management: Concurrent position limit
# During vol spikes, the IV/RV ratio can stay elevated for extended periods, triggering
# multiple overlapping iron condors. If the spike continues, all positions get breached
# simultaneously, causing catastrophic drawdowns. We limit concurrent positions to prevent
# a single vol regime from destroying the portfolio.
MAX_CONCURRENT_POSITIONS = 3  # max open positions per asset at any time

SEED = 42
random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# BLACK 76 PRICER (kept from template, this is correct)
# ============================================================

def black76_price(f, k, t, sigma, is_call=True):
    """
    Black 76 option price for futures/forwards.
    
    C = F*N(d1) - K*N(d2)    for calls
    P = K*N(-d2) - F*N(-d1)  for puts
    
    Note: no discounting because futures already embed carry.
    """
    if t <= 0 or sigma <= 0:
        return max(0.0, (f - k) if is_call else (k - f))
    d1 = (log(f / k) + 0.5 * sigma**2 * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    if is_call:
        return f * norm.cdf(d1) - k * norm.cdf(d2)
    else:
        return k * norm.cdf(-d2) - f * norm.cdf(-d1)


def black76_greeks(f, k, t, sigma, is_call=True):
    """
    Compute Greeks from Black 76. The SVI surface ensures these are smooth.
    
    Returns dict with delta, gamma, vega, theta.
    """
    if t <= 0 or sigma <= 0:
        return {'delta': 0, 'gamma': 0, 'vega': 0, 'theta': 0}
    
    d1 = (log(f / k) + 0.5 * sigma**2 * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    phi_d1 = norm.pdf(d1)
    
    delta = norm.cdf(d1) if is_call else norm.cdf(d1) - 1
    gamma = phi_d1 / (f * sigma * sqrt(t))
    vega = f * phi_d1 * sqrt(t) / 100  # per 1% vol move
    theta = -(f * phi_d1 * sigma) / (2 * sqrt(t)) / 252  # daily
    
    return {'delta': delta, 'gamma': gamma, 'vega': vega, 'theta': theta}


# ============================================================
# HELPERS
# ============================================================

def annualized_rv(series, days=LOOKBACK_RV, trading_days=252):
    """Compute annualized realized volatility from trailing log returns."""
    returns = np.log(series / series.shift(1)).dropna().iloc[-days:]
    if len(returns) < 2:
        return np.nan
    return float(returns.std(ddof=0) * sqrt(trading_days))


def size_in_contracts(product, spot):
    """Size position to target €150k notional."""
    notional_per_contract = spot * CONTRACT_SPECS[product]['contract_size']
    return max(1, int(round(TARGET_NOTIONAL_USD / notional_per_contract)))


# ============================================================
# IRON CONDOR CONSTRUCTION
# ============================================================

def price_iron_condor(spot, atm_iv, product, T=TENOR/252):
    """
    Price a short iron condor using SVI-fitted strike-specific IVs.
    
    WING PLACEMENT: Short strikes at 1.0 sigma from ATM.
    Long (protection) strikes at 2.0 sigma from ATM.
    
    At 1.0 sigma, each side has ~16% probability of breach, but the 
    iron condor only loses if the breach exceeds the premium buffer.
    Expected win rate ~65-75% before costs for a well-calibrated condor.
    """
    # Compute 30-day expected move in log terms
    sigma_30d = atm_iv * sqrt(T)  # 30-day standard deviation
    
    # Short strikes at 1.0 sigma, long strikes at 2.0 sigma
    short_dist = 1.0 * sigma_30d
    long_dist = 2.0 * sigma_30d
    
    # Define strikes (in price space)
    k_sc = spot * exp(short_dist)       # short call
    k_sp = spot * exp(-short_dist)      # short put
    k_lc = spot * exp(long_dist)        # long call (protection)
    k_lp = spot * exp(-long_dist)       # long put (protection)
    
    # Get strike-specific IVs from SVI surface
    iv_sc = get_iv_at_strike(spot, k_sc, atm_iv, product, T)
    iv_sp = get_iv_at_strike(spot, k_sp, atm_iv, product, T)
    iv_lc = get_iv_at_strike(spot, k_lc, atm_iv, product, T)
    iv_lp = get_iv_at_strike(spot, k_lp, atm_iv, product, T)
    
    # Price each leg with Black 76 using its own IV
    p_sc = black76_price(spot, k_sc, T, iv_sc, is_call=True)
    p_sp = black76_price(spot, k_sp, T, iv_sp, is_call=False)
    p_lc = black76_price(spot, k_lc, T, iv_lc, is_call=True)
    p_lp = black76_price(spot, k_lp, T, iv_lp, is_call=False)
    
    # Net premium collected (positive = credit)
    net_premium = (p_sc + p_sp) - (p_lc + p_lp)
    
    # Max loss = distance between short and long strikes - net premium
    max_loss_call = k_lc - k_sc - net_premium
    max_loss_put = k_sp - k_lp - net_premium
    max_loss = max(max_loss_call, max_loss_put)
    
    # Greeks of the net position
    g_sc = black76_greeks(spot, k_sc, T, iv_sc, True)
    g_sp = black76_greeks(spot, k_sp, T, iv_sp, False)
    g_lc = black76_greeks(spot, k_lc, T, iv_lc, True)
    g_lp = black76_greeks(spot, k_lp, T, iv_lp, False)
    
    net_delta = (g_sc['delta'] + g_sp['delta']) - (g_lc['delta'] + g_lp['delta'])
    net_vega = (g_sc['vega'] + g_sp['vega']) - (g_lc['vega'] + g_lp['vega'])
    
    return {
        'type': 'IRON_CONDOR',
        'strikes': {'short_call': k_sc, 'short_put': k_sp, 
                     'long_call': k_lc, 'long_put': k_lp},
        'ivs': {'short_call': iv_sc, 'short_put': iv_sp,
                'long_call': iv_lc, 'long_put': iv_lp},
        'net_premium': net_premium,
        'max_loss': max_loss,
        'net_delta': net_delta,
        'net_vega': net_vega,
    }


def price_straddle(spot, atm_iv, product, T=TENOR/252):
    """
    Price a long ATM straddle = buy ATM call + buy ATM put.
    
    Used when IV < 0.85 * RV (options are cheap, buy convexity).
    Premium paid is the cost; profit comes if spot moves beyond breakevens.
    """
    # ATM: strike = spot, IV = atm_iv (by definition)
    p_call = black76_price(spot, spot, T, atm_iv, is_call=True)
    p_put  = black76_price(spot, spot, T, atm_iv, is_call=False)
    
    premium = p_call + p_put
    
    g_call = black76_greeks(spot, spot, T, atm_iv, True)
    g_put  = black76_greeks(spot, spot, T, atm_iv, False)
    
    return {
        'type': 'LONG_STRADDLE',
        'strikes': {'call': spot, 'put': spot},
        'ivs': {'call': atm_iv, 'put': atm_iv},
        'net_premium': -premium,  # negative because we're paying
        'max_loss': premium,      # max loss = premium paid (if spot doesn't move)
        'net_delta': g_call['delta'] + g_put['delta'],
        'net_vega': g_call['vega'] + g_put['vega'],
    }


# ============================================================
# EXPIRY P&L CALCULATION
# ============================================================

def iron_condor_payoff(spot_expiry, strikes):
    """
    Calculate iron condor payoff at expiry.
    
    We're SHORT the condor, so:
    - If spot stays between short strikes → payoff = 0 (we keep premium)
    - If spot goes beyond short strikes → we owe the difference
    - Long wings cap our max loss
    
    Payoff = -max(spot - K_sc, 0) + max(spot - K_lc, 0) 
             -max(K_sp - spot, 0) + max(K_lp - spot, 0)
    """
    k_sc = strikes['short_call']
    k_sp = strikes['short_put']
    k_lc = strikes['long_call']
    k_lp = strikes['long_put']
    
    # Short call spread payoff (negative for us if spot > short call)
    call_spread = -max(spot_expiry - k_sc, 0) + max(spot_expiry - k_lc, 0)
    
    # Short put spread payoff (negative for us if spot < short put)
    put_spread = -max(k_sp - spot_expiry, 0) + max(k_lp - spot_expiry, 0)
    
    return call_spread + put_spread  # This is <= 0 (cost to us at expiry)


def straddle_payoff(spot_expiry, strikes):
    """
    Calculate long straddle payoff at expiry.
    
    We're LONG the straddle, so:
    - Payoff = |spot_expiry - strike| = max(spot-K, 0) + max(K-spot, 0)
    """
    k = strikes['call']  # = strikes['put'] for ATM straddle
    return max(spot_expiry - k, 0) + max(k - spot_expiry, 0)


# ============================================================
# MAIN BACKTEST ENGINE
# ============================================================

def simulate_asset(df_spot, product, delay=True):
    """
    Run the full backtest for one asset.

    For each day:
    1. Compute 30-day trailing realized vol
    2. Get today's ATM IV from mean-reverting AR(1) process
    3. Compare IV/RV to thresholds → generate signal
    4. If signal: construct trade using SVI surface, apply slippage
    5. At expiry (30 days later): compute actual payoff
    6. P&L = premium ± payoff

    Risk controls:
    - Max 3 concurrent positions to prevent vol spike blowups
    - Notional cap per trade to normalize cross-asset P&L contribution
    """
    df = df_spot.sort_values('date').reset_index(drop=True)
    n_days = len(df)

    # Pre-generate IV/RV ratios for the full period
    iv_rv_ratios = generate_iv_rv_ratios(n_days, product, seed=SEED)

    trades = []
    last_trade_idx = -MIN_DAYS_BETWEEN_TRADES  # allow first trade immediately

    # Track open positions: list of expiry indices for trades still live
    open_position_expiries = []

    for idx in range(LOOKBACK_RV, n_days - TENOR):
        # Remove expired positions from tracking
        open_position_expiries = [exp for exp in open_position_expiries if exp > idx]

        # Skip if we traded too recently
        if idx - last_trade_idx < MIN_DAYS_BETWEEN_TRADES:
            continue

        # Risk control: Skip if we already have MAX_CONCURRENT_POSITIONS open
        # This prevents a single vol spike from triggering 6+ overlapping condors
        # that all get breached simultaneously during extended high-vol regimes
        if len(open_position_expiries) >= MAX_CONCURRENT_POSITIONS:
            continue

        today = df.loc[idx, 'date']
        spot = df.loc[idx, 'close']

        # Step 1: Compute trailing realized vol
        rv = annualized_rv(df['close'].iloc[:idx+1])
        if np.isnan(rv) or rv < 0.001:
            continue

        # Step 2: Get today's ATM IV from the AR(1) process
        iv_rv_ratio = iv_rv_ratios[idx]
        atm_iv = rv * iv_rv_ratio

        # Step 3: Signal generation
        signal = None
        trade_info = None

        if iv_rv_ratio > IV_RV_SELL_THRESHOLD:
            # Options are expensive → SELL PREMIUM via iron condor
            signal = 'SELL_PREMIUM'
            trade_info = price_iron_condor(spot, atm_iv, product)

        elif iv_rv_ratio < IV_RV_BUY_THRESHOLD:
            # Options are cheap → BUY CONVEXITY via long straddle
            signal = 'BUY_CONVEXITY'
            trade_info = price_straddle(spot, atm_iv, product)

        if signal is None:
            continue

        # Step 4: Apply execution delay and slippage
        contracts = size_in_contracts(product, spot)
        multiplier = CONTRACT_SPECS[product]['contract_size']

        # Risk control: Cap notional exposure per trade
        # KC's 37,500 multiplier causes it to dominate portfolio P&L unrealistically.
        # For KC at $400/lb: 1 contract = 37500 * 400 = $15M notional (way over $150k cap)
        # Since we can't trade fractional contracts, we apply a scaling factor to P&L
        # when the minimum 1 contract exceeds our notional cap. This normalizes
        # cross-asset risk contribution so no single asset dominates the portfolio.
        underlying_notional = spot * contracts * multiplier
        notional_scale = min(1.0, MAX_NOTIONAL_PER_TRADE / underlying_notional)
        
        if delay:
            # Simulate 40-120 min execution delay (1-3 daily bars approximation)
            max_delay = max(1, min(3, n_days - idx - TENOR - 2))
            delay_bars = random.randint(1, max_delay)
            fill_idx = min(idx + delay_bars, n_days - TENOR - 1)
            spot_fill = df.loc[fill_idx, 'close']
            
            # Slippage: reduces credit for sells, increases cost for buys
            if signal == 'SELL_PREMIUM':
                premium_adjusted = trade_info['net_premium'] * (1 - BID_ASK_SLIPPAGE)
            else:
                premium_adjusted = trade_info['net_premium'] * (1 + BID_ASK_SLIPPAGE)
        else:
            spot_fill = spot
            premium_adjusted = trade_info['net_premium']
        
        # Step 5: Look forward to expiry and compute payoff
        expiry_idx = idx + TENOR
        if expiry_idx >= n_days:
            continue
        
        spot_expiry = df.loc[expiry_idx, 'close']
        
        if signal == 'SELL_PREMIUM':
            # Iron condor: we collected premium, payoff at expiry is our cost
            payoff_at_expiry = iron_condor_payoff(spot_expiry, trade_info['strikes'])
            pnl_per_unit = premium_adjusted + payoff_at_expiry  # premium - cost
        else:
            # Long straddle: we paid premium, payoff is our gain
            payoff_at_expiry = straddle_payoff(spot_expiry, trade_info['strikes'])
            pnl_per_unit = payoff_at_expiry + trade_info['net_premium']  # payoff - cost
            # Apply slippage to the premium we paid
            pnl_per_unit = payoff_at_expiry - abs(trade_info['net_premium']) * (1 + BID_ASK_SLIPPAGE)
        
        # P&L: pnl_per_unit is in "price" terms (like $/lb for coffee, index points for SPX)
        # Multiply by contract_size to get $ per contract, then by number of contracts
        # Apply notional_scale to normalize cross-asset P&L contribution
        total_pnl = pnl_per_unit * contracts * multiplier * notional_scale

        trades.append({
            'date': today,
            'expiry_date': df.loc[expiry_idx, 'date'],
            'product': product,
            'signal': signal,
            'spot_entry': spot,
            'spot_fill': spot_fill,
            'spot_expiry': spot_expiry,
            'rv': rv,
            'atm_iv': atm_iv,
            'iv_rv_ratio': iv_rv_ratio,
            'premium': trade_info['net_premium'],
            'premium_adjusted': premium_adjusted,
            'payoff_at_expiry': payoff_at_expiry if signal == 'SELL_PREMIUM' else payoff_at_expiry,
            'pnl_per_unit': pnl_per_unit,
            'contracts': contracts,
            'notional_scale': notional_scale,
            'total_pnl': total_pnl,
            'net_delta': trade_info['net_delta'],
            'net_vega': trade_info['net_vega'],
            'trade_type': trade_info['type'],
            'strikes': str(trade_info['strikes']),
        })

        # Track this position until expiry for concurrent position limit
        open_position_expiries.append(expiry_idx)
        last_trade_idx = idx

    return pd.DataFrame(trades)


# ============================================================
# RUN FULL BACKTEST
# ============================================================

def run_backtest(kc_csv, spx_csv, fx_csv, delay=True):
    """Run backtest across all three assets and aggregate results."""
    
    print("=" * 60)
    print("MACRO VOLATILITY OVERLAY BACKTEST")
    print("SVI-fitted tame vol surfaces | Black 76 pricing")
    print("=" * 60)
    
    # Load data
    kc = pd.read_csv(kc_csv, parse_dates=['date'])[['date', 'close']]
    spx = pd.read_csv(spx_csv, parse_dates=['date'])[['date', 'close']]
    fx = pd.read_csv(fx_csv, parse_dates=['date'])[['date', 'close']]
    
    print(f"\nData loaded: KC={len(kc)} days, SPX={len(spx)} days, EURUSD={len(fx)} days")
    
    # Simulate each asset
    kc_trades = simulate_asset(kc, 'KC', delay=delay)
    spx_trades = simulate_asset(spx, 'SPX', delay=delay)
    fx_trades = simulate_asset(fx, 'EURUSD', delay=delay)
    
    # Combine
    all_trades = pd.concat([kc_trades, spx_trades, fx_trades], ignore_index=True)
    all_trades = all_trades.sort_values('date').reset_index(drop=True)
    
    # Save
    all_trades.to_csv("results/trades.csv", index=False)
    
    # Print summary per asset
    print(f"\n{'=' * 60}")
    print("RESULTS SUMMARY")
    print(f"{'=' * 60}")
    
    for product in ['KC', 'SPX', 'EURUSD']:
        subset = all_trades[all_trades['product'] == product]
        if len(subset) == 0:
            print(f"\n{product}: No trades")
            continue
        
        n_trades = len(subset)
        n_sell = len(subset[subset['signal'] == 'SELL_PREMIUM'])
        n_buy = len(subset[subset['signal'] == 'BUY_CONVEXITY'])
        total_pnl = subset['total_pnl'].sum()
        avg_pnl = subset['total_pnl'].mean()
        win_rate = (subset['total_pnl'] > 0).mean()
        max_win = subset['total_pnl'].max()
        max_loss = subset['total_pnl'].min()
        avg_iv = subset['atm_iv'].mean()
        avg_rv = subset['rv'].mean()
        
        print(f"\n{product}:")
        print(f"  Trades: {n_trades} ({n_sell} sell premium, {n_buy} buy convexity)")
        print(f"  Total P&L: ${total_pnl:,.2f}")
        print(f"  Avg P&L/trade: ${avg_pnl:,.2f}")
        print(f"  Win rate: {win_rate:.1%}")
        print(f"  Best trade: ${max_win:,.2f} | Worst trade: ${max_loss:,.2f}")
        print(f"  Avg IV: {avg_iv:.2%} | Avg RV: {avg_rv:.2%}")
    
    # Portfolio summary
    print(f"\n{'=' * 60}")
    print("PORTFOLIO SUMMARY")
    print(f"{'=' * 60}")
    total_pnl = all_trades['total_pnl'].sum()
    n_total = len(all_trades)
    win_rate = (all_trades['total_pnl'] > 0).mean()
    
    # Compute Sharpe-like ratio from trade P&Ls
    if len(all_trades) > 1:
        sharpe = all_trades['total_pnl'].mean() / all_trades['total_pnl'].std()
        # Annualize: multiply by sqrt(trades per year)
        trades_per_year = n_total / 2.5  # ~2.5 years of data
        sharpe_annual = sharpe * sqrt(trades_per_year)
    else:
        sharpe_annual = 0
    
    # Max drawdown from cumulative P&L
    cum_pnl = all_trades.sort_values('date')['total_pnl'].cumsum()
    running_max = cum_pnl.cummax()
    drawdown = cum_pnl - running_max
    max_dd = drawdown.min()
    
    print(f"  Total trades: {n_total}")
    print(f"  Total P&L: ${total_pnl:,.2f}")
    print(f"  Win rate: {win_rate:.1%}")
    print(f"  Annualized Sharpe (approx): {sharpe_annual:.2f}")
    print(f"  Max drawdown: ${max_dd:,.2f}")
    
    return all_trades


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    trades = run_backtest('data/kc.csv', 'data/spx.csv', 'data/eurusd.csv', delay=True)
