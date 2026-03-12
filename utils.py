import numpy as np
from scipy.stats import norm
import yfinance as yf


# ──────────────────────────────────────────────
# Data fetching
# ──────────────────────────────────────────────

def fetch_aapl_realtime():
    """
    Fetch current AAPL price + compute annualised volatility
    from the last 60 trading days of close prices.
    Returns (S0, sigma, hist_close_series).
    """
    ticker = yf.Ticker("AAPL")
    hist = ticker.history(period="3mo")          # ~60 trading days
    S0 = float(hist["Close"].iloc[-1])
    log_ret = np.log(hist["Close"] / hist["Close"].shift(1)).dropna()
    sigma = float(log_ret.std() * np.sqrt(252))
    return S0, sigma, hist["Close"]


def fetch_aapl_history(period="1y"):
    """Return full OHLCV history for the given period."""
    return yf.Ticker("AAPL").history(period=period)


# ──────────────────────────────────────────────
# GBM simulation
# ──────────────────────────────────────────────

def simulate_gbm_paths(S0, r, sigma, T, steps, n_paths):
    """
    Simulate Geometric Brownian Motion paths.

    Returns
    -------
    t     : 1-D array of shape (steps+1,)  – time grid [0, T]
    paths : 2-D array of shape (n_paths, steps+1)
    """
    dt = T / steps
    t = np.linspace(0, T, steps + 1)
    paths = np.zeros((n_paths, steps + 1))
    paths[:, 0] = S0
    for i in range(1, steps + 1):
        z = np.random.standard_normal(n_paths)
        paths[:, i] = paths[:, i - 1] * np.exp(
            (r - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
        )
    return t, paths


# ──────────────────────────────────────────────
# Pricing
# ──────────────────────────────────────────────

def monte_carlo_option_price(paths, K, r, T, option_type="call"):
    """Discount expected payoff of simulated paths."""
    final = paths[:, -1]
    if option_type == "call":
        payoffs = np.maximum(final - K, 0)
    else:
        payoffs = np.maximum(K - final, 0)
    return float(np.exp(-r * T) * np.mean(payoffs))


def black_scholes_price(S0, K, r, sigma, T, option_type="call"):
    """Closed-form Black-Scholes price."""
    if T <= 0:
        if option_type == "call":
            return float(max(S0 - K, 0))
        return float(max(K - S0, 0))
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == "call":
        return float(S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))
    return float(K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1))


# ──────────────────────────────────────────────
# Greeks
# ──────────────────────────────────────────────

def compute_greeks(S0, K, r, sigma, T):
    """
    Return a dict of BS Greeks for a call and put.
    Keys: delta_call, delta_put, gamma, vega, theta_call, theta_put, rho_call, rho_put
    """
    if T <= 0:
        return {k: 0.0 for k in
                ["delta_call", "delta_put", "gamma", "vega",
                 "theta_call", "theta_put", "rho_call", "rho_put"]}
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d1 = norm.pdf(d1)
    cdf_d1 = norm.cdf(d1)
    cdf_d2 = norm.cdf(d2)
    sqrt_T = np.sqrt(T)

    gamma = pdf_d1 / (S0 * sigma * sqrt_T)
    vega  = S0 * pdf_d1 * sqrt_T / 100          # per 1 % vol move

    theta_call = (-(S0 * pdf_d1 * sigma) / (2 * sqrt_T)
                  - r * K * np.exp(-r * T) * cdf_d2) / 365
    theta_put  = (-(S0 * pdf_d1 * sigma) / (2 * sqrt_T)
                  + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365

    return {
        "delta_call": float(cdf_d1),
        "delta_put":  float(cdf_d1 - 1),
        "gamma":      float(gamma),
        "vega":       float(vega),
        "theta_call": float(theta_call),
        "theta_put":  float(theta_put),
        "rho_call":   float(K * T * np.exp(-r * T) * cdf_d2  / 100),
        "rho_put":    float(-K * T * np.exp(-r * T) * norm.cdf(-d2) / 100),
    }


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def percentile_band(paths, low=10, high=90):
    """Return (p_low, p_median, p_high) arrays over time."""
    return (np.percentile(paths, low, axis=0),
            np.percentile(paths, 50, axis=0),
            np.percentile(paths, high, axis=0))