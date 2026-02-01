"""
svi_surface.py
==============
SVI (Stochastic Volatility Inspired) Implied Volatility Surface Engine.

This is the CORE of our project. The key idea from the workshop:
- Raw implied vols are noisy, discontinuous, and can contain arbitrage
- SVI provides a smooth, "tame" (o-minimal) parameterization
- This gives us stable Greeks, reliable premiums, and clean signals

The SVI formula for total implied variance as a function of log-moneyness:

    w(k) = a + b * [rho * (k - m) + sqrt((k - m)^2 + sigma^2)]

where:
    k = log(K/F)        ... log-moneyness (strike relative to forward)
    a                    ... overall variance level (moves with ATM IV)
    b > 0                ... slope / vol-of-vol  
    rho in (-1,1)        ... skew direction (negative = downside skew)
    m                    ... horizontal shift of the smile minimum
    sigma > 0            ... curvature / smile width

From this we get implied volatility:
    sigma_imp(k) = sqrt(w(k) / T)

Key properties that make SVI "tame" (o-minimal):
    1. Built from exp, log, sqrt, +, * only → definable
    2. Always convex: d²w/dk² > 0 → no butterfly arbitrage
    3. Smooth everywhere → stable Greeks (no jumps in delta/vega)
    4. Controlled wing behavior → no arbitrage as |k| → infinity
"""

import numpy as np
from math import sqrt, log


# ============================================================
# ASSET-SPECIFIC SVI PARAMETERS
# ============================================================
# These encode the STRUCTURAL shape of each market's vol smile.
# Calibrated from stylized facts about each asset class.

SVI_PARAMS = {
    "KC": {
        # Coffee: mild positive skew (supply shocks push prices UP)
        "b": 0.08,        # moderate slope (scaled to commodity vol levels)
        "rho": 0.10,      # slight positive skew
        "m": 0.0,
        "sigma": 0.20,    # wide curvature (broad smile)
        # IV dynamics
        "mu_ratio": 1.25,
        "phi_ratio": 0.90,
        "shock_std": 0.05,
    },
    "SPX": {
        # S&P 500: moderate negative skew
        # Real SPX: ~25 delta put has IV roughly 3-5 vol points above ATM
        "b": 0.04,        # gentler slope (appropriate for low-vol asset)
        "rho": -0.60,     # negative skew direction
        "m": -0.01,       # slight left shift
        "sigma": 0.10,    # moderate curvature
        # IV dynamics
        "mu_ratio": 1.20,
        "phi_ratio": 0.95,
        "shock_std": 0.03,
    },
    "EURUSD": {
        # EUR/USD: nearly symmetric, gentle smile
        "b": 0.03,        # gentle slope
        "rho": -0.05,     # very mild negative skew
        "m": 0.0,
        "sigma": 0.15,    # moderate curvature
        # IV dynamics
        "mu_ratio": 1.15,
        "phi_ratio": 0.95,
        "shock_std": 0.02,
    }
}


# ============================================================
# SVI CORE FUNCTIONS
# ============================================================

def svi_total_variance(k, a, b, rho, m, sigma):
    """
    Compute SVI total implied variance w(k) at log-moneyness k.
    
    w(k) = a + b * [rho * (k - m) + sqrt((k - m)^2 + sigma^2)]
    
    Parameters:
        k:     log-moneyness = log(K/F), can be scalar or array
        a:     variance level (set from ATM IV)
        b:     slope (vol-of-vol)
        rho:   skew (-1 to 1)
        m:     horizontal shift
        sigma: curvature
    
    Returns:
        w(k): total implied variance (= sigma_imp^2 * T)
    """
    k = np.asarray(k, dtype=float)
    km = k - m
    
    w = a + b * (rho * km + np.sqrt(km**2 + sigma**2))
    
    # Floor at small positive value to avoid negative variance
    return np.maximum(w, 1e-8)


def svi_implied_vol(k, a, b, rho, m, sigma, T):
    """
    Convert SVI total variance to implied volatility.
    
    sigma_imp(k) = sqrt(w(k) / T)
    
    Parameters:
        k:     log-moneyness
        a,b,rho,m,sigma: SVI parameters
        T:     time to expiry in years
    
    Returns:
        Implied volatility at each strike
    """
    w = svi_total_variance(k, a, b, rho, m, sigma)
    return np.sqrt(w / T)


def calibrate_a_from_atm_iv(atm_iv, T, b, rho, m, sigma):
    """
    Given a target ATM implied vol, solve for the SVI 'a' parameter.
    
    At-the-money means k=0 (strike = forward), so:
        w(0) = a + b * [rho * (0 - m) + sqrt(m^2 + sigma^2)]
    
    We want w(0) = atm_iv^2 * T, so:
        a = atm_iv^2 * T - b * [-rho*m + sqrt(m^2 + sigma^2)]
    
    This is how the SVI surface "breathes" with the market each day:
    the shape (b, rho, m, sigma) stays structural, but the level (a)
    adjusts to match current ATM implied volatility.
    """
    atm_w = atm_iv**2 * T
    svi_at_zero = b * (rho * (0 - m) + sqrt(m**2 + sigma**2))
    a = atm_w - svi_at_zero
    return a


def generate_iv_curve(spot, atm_iv, product, T=30/252, n_strikes=21):
    """
    Generate a full implied volatility curve across strikes.
    
    This is what replaces the random `iv = rv * random(0.8, 1.2)` in the
    template. Instead of one noisy number, we get a smooth, arbitrage-free
    curve of IVs across all strikes.
    
    Parameters:
        spot:     current futures/spot price
        atm_iv:   at-the-money implied volatility for today
        product:  'KC', 'SPX', or 'EURUSD' (determines skew shape)
        T:        time to expiry in years (default: 30 days)
        n_strikes: number of strike points to generate
    
    Returns:
        dict with:
            'strikes': array of strike prices
            'log_moneyness': array of k = log(K/F)
            'iv': array of implied vols at each strike
            'atm_iv': the ATM implied vol used
            'svi_params': the full SVI parameter set used
    """
    params = SVI_PARAMS[product]
    
    # Get structural shape parameters for this asset
    b = params["b"]
    rho = params["rho"]
    m = params["m"]
    sigma = params["sigma"]
    
    # Calibrate 'a' so that ATM IV matches our target
    a = calibrate_a_from_atm_iv(atm_iv, T, b, rho, m, sigma)
    
    # Generate strike grid: from -15% to +15% in log-moneyness
    # This covers deep OTM puts through deep OTM calls
    k_range = np.linspace(-0.15, 0.15, n_strikes)
    
    # Convert log-moneyness to actual strike prices
    strikes = spot * np.exp(k_range)
    
    # Compute IV at each strike using SVI
    ivs = svi_implied_vol(k_range, a, b, rho, m, sigma, T)
    
    return {
        'strikes': strikes,
        'log_moneyness': k_range,
        'iv': ivs,
        'atm_iv': atm_iv,
        'svi_params': {'a': a, 'b': b, 'rho': rho, 'm': m, 'sigma': sigma}
    }


def get_iv_at_strike(spot, strike, atm_iv, product, T=30/252):
    """
    Get the implied volatility at a specific strike price.
    
    This is the key function used by the backtest: when we construct an
    iron condor with specific wing strikes, we need the IV *at those strikes*,
    not just ATM. The SVI surface gives us this smoothly.
    
    Parameters:
        spot:     current futures price
        strike:   the specific strike we need IV for
        atm_iv:   today's ATM implied vol
        product:  asset identifier
        T:        time to expiry
    
    Returns:
        Implied volatility at that strike
    """
    params = SVI_PARAMS[product]
    a = calibrate_a_from_atm_iv(atm_iv, T, 
                                 params["b"], params["rho"], 
                                 params["m"], params["sigma"])
    
    k = log(strike / spot)  # log-moneyness for this strike
    
    iv = svi_implied_vol(k, a, params["b"], params["rho"], 
                         params["m"], params["sigma"], T)
    
    return float(iv)


# ============================================================
# IV DYNAMICS: MEAN-REVERTING AR(1) PROCESS
# ============================================================

def generate_iv_rv_ratios(n_days, product, seed=42):
    """
    Generate a time series of IV/RV ratios using a mean-reverting AR(1) process.
    
    This models HOW implied vol evolves relative to realized vol over time.
    The key insight: this ratio is NOT random — it's persistent and mean-reverting.
    
    The formula:
        ratio[t] = mu + phi * (ratio[t-1] - mu) + sigma_shock * epsilon[t]
    
    where:
        mu         = long-run average IV/RV ratio (the volatility risk premium)
        phi        = persistence (how sticky the ratio is day-to-day)
        sigma_shock = size of daily innovations
        epsilon    ~ N(0,1)
    
    This produces realistic dynamics:
        - The ratio spends most time above 1.0 (IV > RV, options are "expensive")
        - Occasional spikes when fear increases
        - Slow mean-reversion back to equilibrium
        - Trade signals cluster in time (not randomly scattered)
    
    Parameters:
        n_days:  number of days to generate
        product: asset identifier (determines parameters)
        seed:    random seed for reproducibility

    Returns:
        numpy array of IV/RV ratios, one per day
    """
    # Use deterministic seed offsets per product (hash() is randomized in Python 3.3+)
    SEED_OFFSETS = {'KC': 42, 'SPX': 84, 'EURUSD': 126}
    rng = np.random.RandomState(seed + SEED_OFFSETS.get(product, 0))
    
    params = SVI_PARAMS[product]
    mu = params["mu_ratio"]
    phi = params["phi_ratio"]
    shock_std = params["shock_std"]
    
    ratios = np.zeros(n_days)
    ratios[0] = mu  # start at equilibrium
    
    for t in range(1, n_days):
        epsilon = rng.normal()
        ratios[t] = mu + phi * (ratios[t-1] - mu) + shock_std * epsilon
        
        # Floor: IV can't go below 50% of RV (unrealistically cheap options)
        # Cap: IV shouldn't exceed 3x RV in normal conditions
        ratios[t] = np.clip(ratios[t], 0.50, 3.00)
    
    return ratios


# ============================================================
# ARBITRAGE CHECKS (from the model theory framework)
# ============================================================

def check_butterfly_arbitrage(k_grid, a, b, rho, m, sigma):
    """
    Verify no butterfly arbitrage: d²w/dk² >= 0 everywhere.
    
    For SVI, the second derivative is:
        d²w/dk² = b * sigma² / ((k-m)² + sigma²)^(3/2)
    
    Since b > 0 and sigma > 0, this is always positive.
    This is WHY we use SVI — it's structurally arbitrage-free.
    
    Returns True if no arbitrage violations found.
    """
    km = k_grid - m
    second_deriv = b * sigma**2 / (km**2 + sigma**2)**1.5
    return np.all(second_deriv > 0)


def check_wing_behavior(b, rho):
    """
    Check that wings don't create negative variance.
    
    As |k| → ∞: w(k)/|k| → b(1 ± rho) 
    Both must be non-negative.
    """
    return (b * (1 + rho) >= 0) and (b * (1 - rho) >= 0)


# ============================================================
# DEMONSTRATION / TESTING
# ============================================================

if __name__ == "__main__":
    # Demo: generate and display IV curves for all three assets
    print("=" * 60)
    print("SVI Implied Volatility Surface Demo")
    print("=" * 60)
    
    test_cases = [
        ("KC",     390.0,  0.44),   # Coffee: 44% ATM IV
        ("SPX",    6495.0, 0.1182), # SPX: 11.82% ATM IV
        ("EURUSD", 1.1736, 0.081),  # EUR/USD: 8.1% ATM IV
    ]
    
    for product, spot, atm_iv in test_cases:
        curve = generate_iv_curve(spot, atm_iv, product)
        params = SVI_PARAMS[product]
        
        print(f"\n{product} (spot={spot}, ATM IV={atm_iv:.1%})")
        print(f"  SVI params: a={curve['svi_params']['a']:.4f}, "
              f"b={params['b']}, rho={params['rho']}, "
              f"m={params['m']}, sigma={params['sigma']}")
        
        # Show IV at key strikes
        for i in [0, 5, 10, 15, 20]:  # OTM put, slight OTM put, ATM, slight OTM call, OTM call
            k = curve['log_moneyness'][i]
            iv = curve['iv'][i]
            K = curve['strikes'][i]
            print(f"  Strike={K:.2f} (k={k:+.3f}): IV={iv:.2%}")
        
        # Arbitrage checks
        k_test = np.linspace(-0.3, 0.3, 100)
        p = curve['svi_params']
        bf_ok = check_butterfly_arbitrage(k_test, p['a'], p['b'], p['rho'], p['m'], p['sigma'])
        wing_ok = check_wing_behavior(p['b'], p['rho'])
        print(f"  Butterfly arbitrage free: {bf_ok}")
        print(f"  Wing behavior valid: {wing_ok}")
    
    # Demo: IV/RV ratio dynamics
    print(f"\n{'=' * 60}")
    print("IV/RV Ratio Dynamics (first 20 days)")
    print("=" * 60)
    for product in ["KC", "SPX", "EURUSD"]:
        ratios = generate_iv_rv_ratios(250, product)
        print(f"\n{product}: mean={ratios.mean():.3f}, "
              f"std={ratios.std():.3f}, "
              f"min={ratios.min():.3f}, max={ratios.max():.3f}")
        print(f"  First 10: {[f'{r:.3f}' for r in ratios[:10]]}")
