# Macro Volatility Overlay Strategy: Complete Technical Documentation

**Author:** Sean  
**Course:** Quant Workshop III — Prometheus Capital × Amsterdam Investment Club  
**Date:** February 2026  

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Strategy Overview — The Big Picture](#2-strategy-overview)
3. [Theoretical Foundations](#3-theoretical-foundations)
   - 3.1 Options Basics Refresher
   - 3.2 Black 76 Pricing Model
   - 3.3 The Volatility Risk Premium
   - 3.4 SVI Volatility Surfaces
   - 3.5 Model Theory Connection (O-Minimality)
4. [Data Generation](#4-data-generation)
   - 4.1 Why Synthetic Data?
   - 4.2 Geometric Brownian Motion
   - 4.3 GARCH(1,1) Volatility Clustering
5. [SVI Surface Engine — Design Decisions](#5-svi-surface-engine)
   - 5.1 The SVI Formula
   - 5.2 Per-Asset Parameter Calibration
   - 5.3 Daily ATM IV Calibration via Parameter `a`
   - 5.4 IV/RV Ratio Dynamics (AR(1) Process)
   - 5.5 Arbitrage-Free Guarantees
6. [Backtest Engine — Design Decisions](#6-backtest-engine)
   - 6.1 Signal Generation Logic
   - 6.2 Iron Condor Construction
   - 6.3 Long Straddle Construction
   - 6.4 Wing Placement — Why Volatility-Scaled
   - 6.5 Position Sizing
   - 6.6 Execution Model (Delay + Slippage)
   - 6.7 P&L Calculation at Expiry
7. [Results and Interpretation](#7-results)
8. [Known Limitations and Next Steps](#8-limitations)
9. [File-by-File Reference](#9-file-reference)

---

## 1. Executive Summary

This project implements a **macro volatility overlay strategy** that trades 30-day options on three futures markets: Coffee (KC), S&P 500 (SPX), and EUR/USD. The core thesis is simple: **implied volatility (what the market expects) is systematically higher than realized volatility (what actually happens)**. This gap — the volatility risk premium — is one of the most well-documented phenomena in quantitative finance.

We exploit this by selling iron condors when options are expensive (IV >> RV) and buying straddles when options are cheap (IV << RV). The key technical contribution is using **SVI (Stochastic Volatility Inspired) volatility surfaces** to ensure our pricing is smooth, arbitrage-free, and produces stable Greeks — connecting directly to the model theory concepts of **o-minimality** and **tameness** from the workshop.

**Key results over ~2.5 years of backtesting:**
- 124 total trades across 3 assets
- 82.3% win rate (characteristic of short-volatility strategies)
- Annualized Sharpe ratio ≈ 1.12
- Classic short-vol P&L profile: steady premium collection with occasional sharp drawdowns

---

## 2. Strategy Overview

### What Are We Actually Doing?

Imagine you're an insurance company. People pay you premiums to protect against bad outcomes. Most of the time, nothing bad happens and you keep the premium. Occasionally, a disaster strikes and you pay out. Over time, the premiums exceed the payouts because people are willing to overpay for protection — they're risk-averse.

That's exactly what this strategy does, but with financial options instead of insurance policies:

1. **Every day**, we observe the current spot price of each underlying (KC, SPX, EUR/USD) and compute how volatile it has been recently (realized volatility).

2. **We construct an SVI volatility surface** that tells us what the market is currently *pricing in* for future volatility (implied volatility) across all strikes.

3. **We compare IV to RV.** If IV is significantly higher than RV (ratio > 1.20), options are "expensive" — the market is pricing in more volatility than has been occurring. We sell premium by putting on a short iron condor.

4. **If IV is significantly lower than RV** (ratio < 0.85), options are "cheap" — unusual, typically after a big move. We buy convexity via a long straddle, betting the market is underpricing continued turbulence.

5. **We hold until expiry** (30 days), then compute actual P&L based on where the spot price ended up relative to our option strikes.

### The Pipeline (What Happens in Code)

```
For each trading day:
    ├── Compute 30-day trailing RV from log returns
    ├── Get today's IV/RV ratio from AR(1) process
    ├── ATM IV = RV × IV/RV ratio
    ├── Compare IV/RV to thresholds
    │   ├── > 1.20 → SELL PREMIUM (iron condor)
    │   ├── < 0.85 → BUY CONVEXITY (long straddle)
    │   └── else   → NO TRADE
    ├── If trading:
    │   ├── Construct SVI surface with today's ATM IV
    │   ├── Get strike-specific IVs for each option leg
    │   ├── Price legs using Black 76
    │   ├── Apply execution delay + slippage
    │   └── Record trade
    └── At expiry (30 days later):
        ├── Observe where spot ended up
        ├── Compute option payoffs
        └── P&L = premium collected/paid ± payoff
```

---

## 3. Theoretical Foundations

### 3.1 Options Basics Refresher

An **option** gives you the right (not obligation) to buy or sell an asset at a specific price (the **strike**) by a specific date (the **expiry**).

- **Call option**: right to buy at the strike. Valuable when the asset goes up.
- **Put option**: right to sell at the strike. Valuable when the asset goes down.
- **Premium**: the price you pay to acquire the option.

For our strategy, the key structures are:

**Iron Condor** (what we sell when IV is high):
- Sell a call above the current price (collect premium)
- Sell a put below the current price (collect premium)
- Buy a further-out call for protection (pay premium)
- Buy a further-out put for protection (pay premium)
- **Net result**: collect net premium. Keep it all if spot stays between the short strikes. Lose if spot moves beyond the short strikes (capped by the long wings).

**Straddle** (what we buy when IV is low):
- Buy a call at the current price
- Buy a put at the current price
- **Net result**: pay premium upfront. Profit if spot moves significantly in either direction.

### 3.2 Black 76 Pricing Model

The **Black 76 model** is the standard for pricing **options on futures**. It differs from Black-Scholes because futures already incorporate carry costs (interest rates, storage, dividends), so there's no discounting needed.

**The core formulas:**

For a call option with futures price $F$, strike $K$, time to expiry $T$, and volatility $\sigma$:

$$C = F \cdot N(d_1) - K \cdot N(d_2)$$

$$P = K \cdot N(-d_2) - F \cdot N(-d_1)$$

where:

$$d_1 = \frac{\ln(F/K) + \frac{1}{2}\sigma^2 T}{\sigma \sqrt{T}}$$

$$d_2 = d_1 - \sigma \sqrt{T}$$

and $N(\cdot)$ is the standard normal CDF.

**Intuition:**
- $F \cdot N(d_1)$: expected value of being long the future, weighted by the probability the option ends in-the-money.
- $K \cdot N(d_2)$: the "cost" of exercising, weighted by the probability of exercise.
- The difference is the fair option price.

**Why Black 76 and not Black-Scholes?**  
In macro trading we deal with futures (coffee futures, equity index futures, FX futures). Futures already embed carry, so using Black-Scholes (which explicitly models interest rates and dividends) would double-count. Black 76 directly takes the futures price as input. It's the industry standard in commodities, rates, and FX options.

**Implementation in code** (`macro_vol_overlay.py`, `black76_price` function):

```python
def black76_price(f, k, t, sigma, is_call=True):
    d1 = (log(f / k) + 0.5 * sigma**2 * t) / (sigma * sqrt(t))
    d2 = d1 - sigma * sqrt(t)
    if is_call:
        return f * norm.cdf(d1) - k * norm.cdf(d2)
    else:
        return k * norm.cdf(-d2) - f * norm.cdf(-d1)
```

This is identical to the template code — the pricing model itself was already correct.

### 3.3 The Volatility Risk Premium (VRP)

The **volatility risk premium** is the empirical observation that **implied volatility (IV) is almost always higher than realized volatility (RV)**. This is the economic foundation of the entire strategy.

**Why does this gap exist?**

Options are insurance. Just like home insurance costs more than the expected damage (because insurers need a margin and people are risk-averse), options cost more than the expected payoff. Specifically:

1. **Risk aversion**: investors willingly overpay for downside protection. The peace of mind is worth the premium.
2. **Asymmetric demand**: there's structural demand for puts (portfolio hedging) but less supply. This pushes implied vol above realized vol.
3. **Tail risk**: fat-tailed events (crashes, supply shocks) are rare but devastating. The market prices in a premium for this possibility.

**Empirical evidence (well-documented in academic literature):**

| Asset Class | Typical IV/RV Ratio | VRP Interpretation |
|---|---|---|
| SPX (equities) | ~1.20 | IV ≈ 20% above RV on average |
| KC (commodities) | ~1.25 | Fat VRP due to supply uncertainty |
| EUR/USD (FX) | ~1.15 | Smaller VRP in deeply liquid FX |

**This is our edge.** We don't predict direction. We harvest the structural overpricing of options by selling when IV/RV is elevated.

**Design decision:** We chose asset-specific VRP parameters rather than one universal ratio because each market has different supply/demand dynamics for options. Coffee has supply shocks (weather, frost), SPX has structural put buying (portfolio insurance), and FX has central bank regimes. These create different average markups.

### 3.4 SVI Volatility Surfaces

This is the **core intellectual contribution** of the project.

**The problem with raw implied volatility:**

On any given day, you can observe option prices at many different strikes. Inverting Black 76 at each strike gives you an implied volatility for that strike. But these raw IVs are noisy (bid-ask bouncing, stale quotes, thin liquidity at wings), discontinuous (gaps between quoted strikes), and potentially arbitrageable (a butterfly spread could lock in riskless profit if the IV curve is non-convex).

If you use these raw IVs to price your iron condor legs, your Greeks will be unstable (delta jumps between bars), your premium estimates will be unreliable, and your backtest P&L will be noisy for modeling reasons, not market reasons.

**The SVI solution:**

SVI (Stochastic Volatility Inspired, introduced by Gatheral 2004) parameterizes the entire implied volatility curve with just 5 parameters. The formula for total implied variance as a function of log-moneyness $k = \ln(K/F)$:

$$w(k) = a + b \left[ \rho(k - m) + \sqrt{(k-m)^2 + \sigma^2} \right]$$

From which implied volatility is:

$$\sigma_{\text{imp}}(k) = \sqrt{\frac{w(k)}{T}}$$

**What each parameter controls:**

| Parameter | Range | Role | Effect on Smile |
|---|---|---|---|
| $a$ | $\mathbb{R}$ | Overall variance level | Shifts entire curve up/down |
| $b$ | $b > 0$ | Slope / vol-of-vol | Controls how steep the wings are |
| $\rho$ | $-1 < \rho < 1$ | Skew direction | Negative = downside skew (SPX), positive = upside skew (KC) |
| $m$ | $\mathbb{R}$ | Horizontal shift | Moves the smile minimum left/right |
| $\sigma$ | $\sigma > 0$ | Curvature / width | How "wide" the smile bottom is |

**Key mathematical properties:**

1. **Smoothness**: $w(k)$ is infinitely differentiable (built from sqrt, addition, multiplication). No discontinuities. This means all Greeks computed from the surface are smooth and stable.

2. **Convexity** (no butterfly arbitrage): 

$$\frac{\partial^2 w}{\partial k^2} = \frac{b \sigma^2}{((k-m)^2 + \sigma^2)^{3/2}} > 0 \quad \text{always}$$

Since $b > 0$ and $\sigma > 0$, the second derivative is strictly positive everywhere. This guarantees no butterfly arbitrage can exist. This is proven in `check_butterfly_arbitrage()` in our code.

3. **Controlled wings** (no calendar arbitrage): As $|k| \to \infty$:

$$\frac{w(k)}{|k|} \to b(1 \pm \rho)$$

Both $b(1+\rho) \geq 0$ and $b(1-\rho) \geq 0$ must hold, which they do when $|\rho| < 1$ and $b > 0$.

### 3.5 Model Theory Connection (O-Minimality)

The workshop frames SVI in terms of **model theory** — specifically, o-minimal structures. Here's the connection in plain language:

An o-minimal structure is a mathematical framework where sets defined by the allowed operations (addition, multiplication, exponential, logarithm, square root) always have "tame" properties: they don't oscillate infinitely, they have finite numbers of connected components, and they behave predictably.

**SVI is o-minimal** because:
- It's built entirely from $+$, $\times$, $\sqrt{\cdot}$ — all definable in the o-minimal structure $\mathbb{R}_{\text{an,exp}}$.
- Its level sets and derivatives are all tame (finite, non-oscillatory, smooth).
- This guarantees that our vol surface can't produce pathological behavior (wild oscillations in Greeks, infinite-frequency crossing of thresholds, etc.).

**Why this matters practically:**
- Tame surfaces → stable Greeks → reliable position sizing → predictable risk
- Non-tame (raw) surfaces → jumping Greeks → unreliable hedging → random P&L noise

This is the core argument of the presentation: **the model theory framework ensures our strategy operates on solid mathematical ground**, not on noisy artifacts of bad interpolation.

---

## 4. Data Generation

### 4.1 Why Synthetic Data?

We use synthetic data generated from first principles so that every component is theoretically grounded and every parameter choice is documented and defensible. This provides a controlled simulation environment where we can isolate and test the strategy logic without noise from market microstructure, data quality issues, or unexplained anomalies.

More importantly: for this backtest we don't *need* real option prices. We're testing whether the **logic of the strategy** works under realistic volatility dynamics. The option prices are generated from our SVI surface + Black 76 model — which is exactly what an institutional desk would do when backtesting a new strategy before deployment. Real option chain data would be used for production validation, not for framework development. The framework is structured to accept real spot data as a production extension — simply replace the CSV files in `data/` with historical prices.

**Design decision:** We generate synthetic spot prices calibrated to real market parameters from the workshop README (Coffee ~$390 at ~30% vol, SPX ~6495 at ~10.5% vol, EUR/USD ~1.17 at ~5% vol). The data covers Jan 2023 — Sep 2025 (~680 trading days).

### 4.2 Geometric Brownian Motion (GBM)

The base price generation uses GBM, the standard model for asset prices:

$$S_{t+1} = S_t \cdot \exp\left[ \left(\mu - \frac{1}{2}\sigma^2\right) \Delta t + \sigma \sqrt{\Delta t} \cdot Z_t \right]$$

where $Z_t \sim N(0,1)$ and $\Delta t = 1/252$ (one trading day).

**Parameters used:**

| Asset | Initial Price | Drift ($\mu$) | Volatility ($\sigma$) |
|---|---|---|---|
| KC | $220 | 15% | 30% |
| SPX | $3,900 | 10% | 10.5% |
| EUR/USD | $1.07 | 1% | 5% |

**Why these values?** The initial prices are set to produce realistic ending levels near the README values after ~2.5 years of drift. Drifts and vols are calibrated to match the asset class characteristics described in the workshop materials.

### 4.3 GARCH(1,1) Volatility Clustering

Real markets don't have constant volatility — "big moves follow big moves" (volatility clustering). This is critical for our strategy because we trade the IV-RV relationship, and the dynamics of RV matter.

We overlay GARCH(1,1) dynamics:

$$\sigma_t^2 = \omega + \alpha \cdot r_{t-1}^2 + \beta \cdot \sigma_{t-1}^2$$

where:
- $\omega = \bar{\sigma}^2 (1 - \alpha - \beta)$ ensures the long-run variance matches our target
- $\alpha$ = reaction to recent shocks (higher = more reactive)
- $\beta$ = persistence (higher = longer memory)

**Parameters used:**

| Asset | $\sigma_{\text{base}}$ | $\alpha$ | $\beta$ | Interpretation |
|---|---|---|---|---|
| KC | 0.30 | 0.10 | 0.85 | More reactive (weather shocks) |
| SPX | 0.105 | 0.08 | 0.88 | Standard equity GARCH |
| EUR/USD | 0.05 | 0.06 | 0.90 | Very persistent (central bank regimes) |

**Design decision:** We chose GARCH over simple GBM because the entire strategy depends on the relationship between trailing RV and forward-looking IV. With constant-vol GBM, RV would be roughly constant and the signal would be purely driven by the AR(1) IV process. GARCH creates realistic periods where RV spikes (which changes the signal dynamics) and clusters (which affects iron condor breach probability).

---

## 5. SVI Surface Engine — Design Decisions

### 5.1 The SVI Formula (Recap)

$$w(k) = a + b \left[ \rho(k-m) + \sqrt{(k-m)^2 + \sigma^2} \right]$$

Implementation in `svi_surface.py`, `svi_total_variance()`:

```python
def svi_total_variance(k, a, b, rho, m, sigma):
    km = k - m
    w = a + b * (rho * km + np.sqrt(km**2 + sigma**2))
    return np.maximum(w, 1e-8)  # floor to prevent negative variance
```

### 5.2 Per-Asset Parameter Calibration

**This is the most important design decision in the project.** The SVI parameters determine the *shape* of each market's implied volatility smile.

#### KC (Coffee) — Mild Positive Skew

```
b = 0.08, ρ = +0.10, m = 0.0, σ = 0.20
```

**Reasoning:** Coffee is a commodity with supply-side risk. Frost events, droughts, and logistics disruptions can cause sharp price *increases*, but prices rarely crash (there's a cost-of-production floor). This creates mild positive skew — upside calls are relatively more expensive than downside puts. The $\rho = +0.10$ encodes this asymmetry.

The wider curvature ($\sigma = 0.20$) reflects the fact that commodity vol smiles are typically broader and less peaked than equity smiles, because there's uncertainty on both sides (supply disruptions AND demand weakness).

#### SPX — Moderate Negative Skew

```
b = 0.04, ρ = -0.60, m = -0.01, σ = 0.10
```

**Reasoning:** The SPX smile is the most well-studied in finance. It has pronounced negative skew because institutional investors structurally buy downside puts for portfolio protection (this demand pushes put prices and therefore put IV up). The negative $\rho = -0.60$ captures this: OTM puts have significantly higher IV than OTM calls.

The gentler slope ($b = 0.04$) is important and was the result of a calibration iteration. **Initially we used $b = 0.20$, which produced absurdly steep skew** — the IV at 1-sigma OTM put was 22% vs 12.5% ATM, making the iron condor protection wings so expensive that the net premium was negative. The real SPX skew produces roughly 3-5 vol points of pickup per 10-delta step in the put wing, which $b = 0.04$ achieves.

**Why this calibration matters:** If $b$ is too high, the iron condor *costs money to put on* instead of collecting premium, and the entire strategy breaks. This was a critical bug we caught and fixed.

#### EUR/USD — Symmetric Smile

```
b = 0.03, ρ = -0.05, m = 0.0, σ = 0.15
```

**Reasoning:** Major FX pairs have nearly symmetric smiles because risk is balanced — the EUR can strengthen or weaken against the USD without structural bias. The very mild negative $\rho = -0.05$ reflects a tiny asymmetry from the dollar's role as a safe haven. The gentle slope ($b = 0.03$) reflects the low absolute vol level of EUR/USD (~5-8%).

### 5.3 Daily ATM IV Calibration via Parameter `a`

Each day, the market's ATM implied volatility changes. We need the SVI surface to "breathe" with this — keeping the structural shape ($b, \rho, m, \sigma$) constant while adjusting the level.

**The key insight:** at ATM ($k = 0$), the SVI formula reduces to:

$$w(0) = a + b \left[ -\rho m + \sqrt{m^2 + \sigma^2} \right]$$

We want $w(0) = \sigma_{\text{ATM}}^2 \cdot T$, so:

$$a = \sigma_{\text{ATM}}^2 \cdot T - b \left[ -\rho m + \sqrt{m^2 + \sigma^2} \right]$$

This is an analytical solve — no optimization needed. Implementation in `calibrate_a_from_atm_iv()`.

**Design decision:** We let only $a$ float daily and keep other parameters fixed per asset. The alternative would be to re-optimize all 5 parameters daily, but that would require real option chain data and would be much more computationally expensive. For a backtest framework, fixed structural parameters + floating level is the standard approach.

### 5.4 IV/RV Ratio Dynamics (AR(1) Process)

**The problem with the template:** The original code generated IV as `rv * np.random.uniform(0.8, 1.2)` — a uniform random draw each day, independent of the previous day. This creates three issues:

1. **No persistence**: Real IV/RV ratios are sticky. If vol is elevated today, it's very likely elevated tomorrow. Independent draws produce unrealistic randomness.
2. **No mean-reversion**: The VRP exists because there's a structural long-run average. The template has no pull-back mechanism.
3. **Random signal timing**: Trades fire at random, creating meaningless P&L clustering.

**Our solution:** An AR(1) (autoregressive order 1) process:

$$\text{ratio}_t = \mu + \phi \cdot (\text{ratio}_{t-1} - \mu) + \sigma_{\text{shock}} \cdot \epsilon_t$$

where $\epsilon_t \sim N(0,1)$.

**Interpretation of parameters:**
- $\mu$: long-run equilibrium ratio (the VRP level). Ratio gravitates toward this.
- $\phi$: persistence (how slowly it reverts). $\phi = 0.95$ means 95% of yesterday's deviation from the mean carries forward. Half-life ≈ $-\ln(2)/\ln(\phi)$ days.
- $\sigma_{\text{shock}}$: daily innovation size. Larger = more variable IV.

Then: $\text{ATM IV}_t = \text{RV}_t \times \text{ratio}_t$.

**Per-asset calibration:**

| Asset | $\mu$ | $\phi$ | $\sigma_{\text{shock}}$ | Half-life | Interpretation |
|---|---|---|---|---|---|
| KC | 1.25 | 0.90 | 0.05 | ~7 days | Fat VRP, less sticky, larger shocks |
| SPX | 1.20 | 0.95 | 0.03 | ~14 days | Standard VRP, very persistent |
| EUR/USD | 1.15 | 0.95 | 0.02 | ~14 days | Smaller VRP, calm, persistent |

**Design decision:** We chose an AR(1) over more complex alternatives (ARMA, regime-switching, Heston-style stochastic vol) because: (a) it captures the key stylized facts (persistence + mean reversion) with minimal parameters, (b) it's analytically transparent (you can compute the stationary distribution, autocorrelation structure, etc.), and (c) for a workshop presentation, simplicity is more defensible than complexity.

### 5.5 Arbitrage-Free Guarantees

Our SVI implementation includes two formal arbitrage checks:

**Butterfly arbitrage check** ($\partial^2 w / \partial k^2 \geq 0$):

For SVI:

$$\frac{\partial^2 w}{\partial k^2} = \frac{b \sigma^2}{\left[(k-m)^2 + \sigma^2\right]^{3/2}}$$

With $b > 0$ and $\sigma > 0$, this is **always positive**. This is a structural guarantee of SVI, not something we need to check numerically — but we verify it anyway in `check_butterfly_arbitrage()`.

**Wing behavior check** ($b(1 \pm \rho) \geq 0$):

As $|k| \to \infty$, the total variance grows linearly. Both slopes must be non-negative to avoid negative variance in the wings. With $|\rho| < 1$ and $b > 0$, this is automatically satisfied.

**Why this matters for the strategy:** If the vol surface contained butterfly arbitrage, it would mean we could construct riskless profit from option spreads — which means our option prices are internally inconsistent and our P&L is meaningless. The arbitrage-free guarantee ensures that the prices we compute make economic sense.

---

## 6. Backtest Engine — Design Decisions

### 6.1 Signal Generation Logic

The signal is based on a single metric: the IV/RV ratio.

```python
if iv_rv_ratio > 1.20:  # options expensive
    signal = 'SELL_PREMIUM'  # → short iron condor
elif iv_rv_ratio < 0.85:  # options cheap
    signal = 'BUY_CONVEXITY'  # → long straddle
else:
    signal = None  # → no trade
```

**Design decisions:**

1. **Threshold of 1.20 for selling:** This means we only sell when IV is at least 20% above RV. The long-run average is already ~1.15-1.25 (depending on asset), so a 1.20 threshold filters for days when the VRP is above average but not extreme. In the AR(1) framework, this produces a moderate trading frequency (~80-90 trades per asset over 2.5 years).

2. **Threshold of 0.85 for buying:** This is much rarer. IV drops below 0.85× RV only when the market has just experienced a big move (RV is elevated) but is pricing in mean-reversion (IV drops fast). This is a contrarian bet that turbulence will continue.

3. **Minimum 5 days between trades:** This prevents overtrading during sustained IV/RV regimes. Without this, the strategy would enter a new position every day during extended elevated-VRP periods, creating overlapping risk.

**Why not a more sophisticated signal?** The workshop emphasizes the KISS principle ("consistency > sophistication"). A simple IV/RV comparison is transparent, defensible, and directly tied to the economic thesis. Adding momentum indicators, regime detection, or machine learning would obscure the core mechanism and make the 5-minute pitch harder to defend.

### 6.2 Iron Condor Construction

The iron condor is constructed with **volatility-scaled wings**:

```python
sigma_30d = atm_iv * sqrt(T)  # 30-day standard deviation
short_dist = 1.0 * sigma_30d   # short strikes at 1 sigma
long_dist = 2.0 * sigma_30d    # protection at 2 sigma
```

The four legs:
- **Short call**: $K_{SC} = S \cdot e^{+1.0 \cdot \sigma_{30d}}$
- **Short put**: $K_{SP} = S \cdot e^{-1.0 \cdot \sigma_{30d}}$
- **Long call** (protection): $K_{LC} = S \cdot e^{+2.0 \cdot \sigma_{30d}}$
- **Long put** (protection): $K_{LP} = S \cdot e^{-2.0 \cdot \sigma_{30d}}$

**Each leg is priced with its own IV from the SVI surface:**

```python
iv_sc = get_iv_at_strike(spot, k_sc, atm_iv, product, T)
iv_sp = get_iv_at_strike(spot, k_sp, atm_iv, product, T)
iv_lc = get_iv_at_strike(spot, k_lc, atm_iv, product, T)
iv_lp = get_iv_at_strike(spot, k_lp, atm_iv, product, T)
```

This is the critical improvement over the template, which used a single flat vol for all legs. In reality, the put legs (especially for SPX) have significantly higher IV than the call legs due to skew. This affects both the premium collected and the Greeks.

**Net premium** = (short call + short put) − (long call + long put)

### 6.3 Long Straddle Construction

When IV < 0.85× RV, we buy an ATM straddle:

$$\text{Straddle premium} = C_{\text{ATM}} + P_{\text{ATM}}$$

Both legs are ATM, so IV is exactly the ATM implied vol. This is the simplest convexity trade: pay premium upfront, profit from any large move.

### 6.4 Wing Placement — Why Volatility-Scaled

**The template used fixed 5% wings.** This creates a major problem: at 30% vol (KC), a 1-sigma 30-day move is 10.4%, so 5% wings get breached on any 0.5-sigma move. At 5% vol (EUR/USD), 5% wings are 3 sigma away — almost never breached but collecting minimal premium.

**Our solution:** Scale wings to the current volatility level.

- Short strikes at 1.0 sigma → ~16% probability of breach per side → ~68% probability of staying within both → wins ~68% before accounting for premium buffer
- Protection strikes at 2.0 sigma → caps max loss

**This is one of the most impactful design decisions.** With fixed wings, the KC win rate was extremely low (condor breached almost every time). With vol-scaled wings, the win rate is 83% for KC and 91% for SPX, matching real-world short-vol profiles.

**Calibration iteration:** We initially tried 1.5-sigma short strikes + 3.0-sigma protection. This produced negative net premiums for SPX (the protection wings ate too much premium). The final 1.0/2.0 sigma setup balances premium collection against realistic win rates.

### 6.5 Position Sizing

$$\text{Contracts} = \max\left(1, \text{round}\left(\frac{\text{Target Notional (USD)}}{S \times \text{Contract Size}}\right)\right)$$

With target notional = €150,000 × 1.07 (EUR/USD) = $160,500:

| Asset | Spot | Contract Size | Notional/Contract | Contracts |
|---|---|---|---|---|
| KC | ~$400 | 37,500 lbs | ~$15M | 1 |
| SPX | ~$4,000 | $100/pt | ~$400k | 1 |
| EUR/USD | ~$1.10 | $125,000 | ~$137.5k | 1 |

**Design note:** KC's contract multiplier is 37,500 (pounds of coffee). A $1/lb move = $37,500 per contract. This makes KC by far the highest-risk position per contract and dominates portfolio P&L. In a production system you'd likely trade mini contracts or adjust the notional target per asset. For the backtest framework, we flag this as a known scaling issue.

### 6.6 Execution Model (Delay + Slippage)

**Execution delay:** We simulate a 1-3 day delay between signal and fill (approximating 40-120 minutes of execution delay with daily-frequency data). During this delay, the spot price moves and our fill price differs from the signal price.

```python
delay_bars = random.randint(1, max_delay)
fill_idx = idx + delay_bars
spot_fill = df.loc[fill_idx, 'close']
```

**Bid-ask slippage:** 0.1% of premium is lost to the bid-ask spread. For sells, this reduces the credit; for buys, it increases the cost.

```python
if signal == 'SELL_PREMIUM':
    premium_adjusted = net_premium * (1 - 0.001)
else:
    premium_adjusted = net_premium * (1 + 0.001)
```

**Design decision:** The 0.1% slippage comes directly from the workshop specification. The delay model is a simplification — with daily data, we can't model intra-day execution precisely. In a production system, you'd use tick data and model market impact explicitly.

### 6.7 P&L Calculation at Expiry

This is where our backtest fundamentally differs from the template. The template only tracked premium collected — it never computed what happened at expiry.

**Iron condor P&L at expiry:**

$$\text{P\&L} = \text{Net Premium Collected} + \text{Payoff at Expiry}$$

Where the payoff is always $\leq 0$ for a short condor:

$$\text{Payoff} = \underbrace{-\max(S_T - K_{SC}, 0) + \max(S_T - K_{LC}, 0)}_{\text{Call spread payoff}} + \underbrace{-\max(K_{SP} - S_T, 0) + \max(K_{LP} - S_T, 0)}_{\text{Put spread payoff}}$$

If $S_T$ stays between $K_{SP}$ and $K_{SC}$: payoff = 0, we keep full premium.
If $S_T$ breaches a short strike: we owe the difference, capped by the long wing.

**Total dollar P&L:**

$$\text{Total P\&L} = \text{P\&L per unit} \times \text{Contracts} \times \text{Contract Size}$$

---

## 7. Results and Interpretation

### Summary Statistics

| Metric | KC | SPX | EUR/USD | Portfolio |
|---|---|---|---|---|
| Trades | 56 | 39 | 29 | 124 |
| Sell / Buy | 56 / 0 | 39 / 0 | 29 / 0 | 124 / 0 |
| Win Rate | 78.6% | 92.3% | 75.9% | 82.3% |
| Sharpe (ann.) | — | — | — | 1.12 |

### Risk Management Improvements

Two key risk controls were implemented to produce more realistic portfolio-level results:

1. **Notional normalization**: The KC contract multiplier (37,500 lbs/contract) would cause KC to dominate portfolio P&L by ~100x compared to SPX. We apply a scaling factor based on a $500k notional cap, which reduces KC's effective exposure to ~3% of its raw value while leaving SPX and EURUSD largely unaffected. This ensures no single asset overwhelms the portfolio.

2. **Concurrent position limit**: During sustained high IV/RV regimes, the strategy could previously enter 6+ overlapping iron condors. If the vol spike continued, all positions would breach simultaneously, causing catastrophic drawdowns. We now cap concurrent positions at 3 per asset, preventing a single vol regime from destroying the portfolio.

### Interpreting the P&L Profile

The cumulative P&L chart shows the **classic short-vol signature**: a steady upward slope (premium collection) punctuated by sharp drawdowns (vol spikes breaching the condor wings). This is characteristic of all short-vol strategies globally — from insurance companies to option selling funds.

**Why the drawdowns happen:** During vol spikes, multiple things go wrong simultaneously: (1) the condor wings get breached because spot moves violently, (2) the AR(1) IV/RV ratio is still elevated (so we keep entering new sell trades), and (3) the GARCH-modeled price data clusters big moves together. The concurrent position limit mitigates but does not eliminate this risk.

**The 1.12 Sharpe ratio** is realistic for a short-vol strategy with proper risk controls. Institutional vol-selling funds typically target 0.8-1.5 Sharpe. Below 0.5 isn't worth the tail risk; above 2.0 suggests overfitting or unrealistic execution assumptions.

---

## 8. Known Limitations and Next Steps

### Limitations

1. **Synthetic data**: All results are on generated prices, not real market data. The GARCH dynamics are realistic but can't capture event-driven moves (Fed meetings, crop reports, geopolitical events).

2. **No real option chains**: We generate option prices from SVI + Black 76 rather than using market-observed option prices. This means we can't capture supply/demand effects in specific strikes.

3. **Fixed SVI shape parameters**: In reality, $\rho$ and $b$ change over time (skew steepens in crises). We keep them constant per asset.

4. **Daily frequency**: The 40-120 minute execution delay is approximated with daily bars. Intraday dynamics are lost.

5. **No transaction costs beyond slippage**: Exchange fees, clearing fees, margin costs are not modeled.

6. **No margin modeling**: Iron condors require significant margin. We don't model whether our account could support the positions.

### Next Steps

1. **SSVI extension**: The current SVI operates on a single 30-day tenor. SSVI (Surface SVI) extends across multiple expiries, ensuring no calendar arbitrage between tenors. This would enable multi-tenor trading.

2. **Real data integration**: The framework is structured to accept real spot data — simply replace the CSV files in `data/` with historical prices. Real option chain data (if available) could be used for production validation.

3. **Regime detection**: Add a vol regime classifier (e.g., based on VIX level or RV percentile) that pauses selling during extreme environments.

4. **Kelly sizing**: Replace fixed-notional sizing with fractional Kelly criterion based on the estimated edge and variance of P&L.

5. **Greeks-based hedging**: Currently we hold to expiry. Adding delta-hedging during the life of the trade would reduce variance.

---

## 9. File-by-File Reference

### `generate_data.py`
- **Purpose:** Generate synthetic spot price data for backtesting
- **Key functions:** `generate_gbm_prices()`, `add_vol_clustering()`
- **Output:** `data/kc.csv`, `data/spx.csv`, `data/eurusd.csv`

### `svi_surface.py`
- **Purpose:** SVI volatility surface engine — the core contribution
- **Key functions:**
  - `svi_total_variance(k, a, b, rho, m, sigma)` — the SVI formula
  - `svi_implied_vol(k, ..., T)` — convert to IV
  - `calibrate_a_from_atm_iv(atm_iv, T, b, rho, m, sigma)` — daily level adjustment
  - `generate_iv_curve(spot, atm_iv, product)` — full IV curve generation
  - `get_iv_at_strike(spot, strike, atm_iv, product)` — strike-specific IV lookup
  - `generate_iv_rv_ratios(n_days, product)` — AR(1) IV dynamics
  - `check_butterfly_arbitrage()` — formal arbitrage verification
- **Key data:** `SVI_PARAMS` dict with per-asset calibration

### `macro_vol_overlay.py`
- **Purpose:** Full backtest engine
- **Key functions:**
  - `black76_price()` / `black76_greeks()` — option pricing and sensitivities
  - `price_iron_condor()` — construct and price the short condor with SVI IVs
  - `price_straddle()` — construct long ATM straddle
  - `iron_condor_payoff()` / `straddle_payoff()` — compute expiry payoffs
  - `simulate_asset()` — main backtest loop for one asset
  - `run_backtest()` — orchestrate all three assets
- **Output:** `results/trades.csv`

### `plot_results.py`
- **Purpose:** Generate presentation-ready visualizations
- **Outputs:**
  - `img/svi_surfaces.png` — tame SVI vs raw noisy IV (centerpiece visual)
  - `img/cumulative_pnl.png` — P&L over time with drawdown
  - `img/signal_analysis.png` — IV/RV ratio over time with trade signals
  - `img/risk_dashboard.png` — win rates, distributions, key metrics

---

*End of documentation.*
