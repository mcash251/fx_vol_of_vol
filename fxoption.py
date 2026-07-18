# -*- coding: utf-8 -*-
"""
fxoption.py — FX_Option class for the FX Options SABR Trading System
======================================================================

Prices FX options using Black-76 (forward as underlying) with SABR-implied
volatility.  Provides Greeks, SABR volga, expected return, and stress P&L.

Notional is $1,000,000 per unit.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.stats import norm

warnings.filterwarnings("ignore")

# Import SABR and forward utilities (from option_utilities which re-exports everything)
try:
    from option_utilities import (
        sabr_volatility,
        get_forward_with_fwds,
        interpolate_sabr_params,
    )
except ImportError:
    from utilities import (
        sabr_volatility,
        get_forward_with_fwds,
        interpolate_sabr_params,
    )

NOTIONAL = 1_000_000   # $1M per contract


class FX_Option:
    """
    FX option priced under Black-76 (forward as the underlying asset).

    Parameters
    ----------
    forward          : float  – current forward rate (e.g. 1.0850 for EURUSD)
    strike           : float  – option strike
    time_to_expiry   : float  – time to expiry in years (e.g. 0.5 for 6 months)
    volatility       : float  – implied vol in decimal (e.g. 0.08 for 8%)
    domestic_rate    : float  – risk-free rate in decimal OR percent (auto-detected)
    option_type      : str    – 'call' / 'c' or 'put' / 'p'
    """

    def __init__(
        self,
        forward: float,
        strike: float,
        time_to_expiry: float,
        volatility: float,
        domestic_rate: float,
        option_type: str = "call",
    ):
        self.forward        = float(forward)
        self.strike         = float(strike)
        self.time_to_expiry = float(time_to_expiry)
        self.volatility     = float(volatility)

        # Accept rate as either decimal (0.04) or percent (4.0)
        r = float(domestic_rate)
        self.domestic_rate = r / 100.0 if r > 1.0 else r

        ot = str(option_type).lower().strip()
        if ot in ('c', 'call'):
            self.option_type = 'call'
        elif ot in ('p', 'put'):
            self.option_type = 'put'
        else:
            raise ValueError(f"option_type must be call/put, got: {option_type}")

        self._cache: dict | None = None   # price() result cache

    # ── internals ──────────────────────────────────────────────────────────

    def _d1_d2(self):
        F, K, T, s = self.forward, self.strike, self.time_to_expiry, self.volatility
        denom = s * math.sqrt(max(T, 1e-8))
        if denom < 1e-10:
            return 0.0, 0.0
        d1 = (math.log(F / K) + 0.5 * s * s * T) / denom
        d2 = d1 - denom
        return d1, d2

    def _df(self):
        return math.exp(-self.domestic_rate * max(self.time_to_expiry, 0.0))

    # ── primary pricing ────────────────────────────────────────────────────

    def price(self) -> dict:
        """
        Price the option using Black-76.

        Returns
        -------
        dict with keys: price, delta_f, gamma_f, vega, theta_b76
        All dollar values are for NOTIONAL = $1,000,000.
        """
        F   = self.forward
        K   = self.strike
        T   = self.time_to_expiry
        sig = self.volatility
        r   = self.domestic_rate

        # At or past expiry — intrinsic only
        if T <= 1e-6:
            if self.option_type == 'call':
                intrinsic = max(F - K, 0.0)
            else:
                intrinsic = max(K - F, 0.0)
            self._cache = {
                'price': intrinsic * NOTIONAL, 'delta_f': 0.0,
                'gamma_f': 0.0, 'vega': 0.0, 'theta_b76': 0.0,
            }
            return self._cache

        d1, d2 = self._d1_d2()
        df      = self._df()
        sqrtT   = math.sqrt(T)
        nd1     = norm.pdf(d1)

        if self.option_type == 'call':
            raw_price = df * (F * norm.cdf(d1) - K * norm.cdf(d2))
            delta_f   = df * norm.cdf(d1)
            theta_b76 = (
                -F * nd1 * sig / (2 * sqrtT) * df
                - r * K * norm.cdf(d2) * df
            ) * NOTIONAL / 365.0
        else:
            raw_price = df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
            delta_f   = -df * norm.cdf(-d1)
            theta_b76 = (
                -F * nd1 * sig / (2 * sqrtT) * df
                + r * K * norm.cdf(-d2) * df
            ) * NOTIONAL / 365.0

        denom_g = F * sig * sqrtT
        gamma_f = (df * nd1 / denom_g) * NOTIONAL if denom_g > 0 else 0.0

        # vega: price change per 1% vol move
        vega = F * df * nd1 * sqrtT * NOTIONAL * 0.01

        self._cache = {
            'price':     raw_price * NOTIONAL,
            'delta_f':   delta_f,
            'gamma_f':   gamma_f,
            'vega':      vega,
            'theta_b76': theta_b76,
        }
        return self._cache

    # ── SABR volga ─────────────────────────────────────────────────────────

    def get_volga_sabr(
        self, alpha: float, beta: float, rho: float, nu: float, h: float = 0.10
    ) -> float:
        """
        Sensitivity of option dollar price to vol-of-vol (nu) in the SABR model.
        Computed via central finite difference on nu.
        """
        F, K, T, r = self.forward, self.strike, self.time_to_expiry, self.domestic_rate
        ot = self.option_type

        nu_p = max(nu + h, 1e-6)
        nu_m = max(nu - h, 1e-6)

        vol_p = sabr_volatility(alpha, beta, rho, nu_p, F, K, T)
        vol_m = sabr_volatility(alpha, beta, rho, nu_m, F, K, T)

        opt_p = FX_Option(F, K, T, vol_p, r, ot)
        opt_m = FX_Option(F, K, T, vol_m, r, ot)

        price_p = opt_p.price()['price']
        price_m = opt_m.price()['price']

        return (price_p - price_m) / (2 * h)

    # ── expected return ────────────────────────────────────────────────────

    def get_expected_return(
        self,
        tradedate,
        fwd_date,
        fwds,
        sabr_df,
        currency: str,
    ) -> float:
        """
        Approximate expected P&L for one holding period:
            expected_ret = theta_b76 * holding_days
                         + delta_f_pnl from expected forward move

        Positive = favourable for the holder (negative for short seller).
        """
        try:
            if self._cache is None:
                self.price()
            theta_daily = self._cache.get('theta_b76', 0.0)
            holding_days = max((fwd_date - tradedate).days, 1)
            theta_pnl = theta_daily * holding_days

            # Forward move component: use current forward at fwd_date tenor
            fwd_term = max((fwd_date - tradedate).days / 365.0, 1e-4)
            try:
                F_fwd = get_forward_with_fwds(fwds, currency, fwd_term)
                delta_pnl = self._cache['delta_f'] * (F_fwd - self.forward) * NOTIONAL
            except Exception:
                delta_pnl = 0.0

            return float(theta_pnl + delta_pnl)
        except Exception:
            return 0.0

    # ── stress scenarios ───────────────────────────────────────────────────

    def _stress_pnl(self, move_factor: float) -> float:
        """Compute P&L after forward moves by move_factor (as fraction of forward)."""
        T   = max(self.time_to_expiry, 1.0 / 252)
        new_fwd = self.forward * (1 + move_factor)
        stressed = FX_Option(
            new_fwd, self.strike, T, self.volatility, self.domestic_rate, self.option_type
        )
        if self._cache is None:
            self.price()
        return stressed.price()['price'] - self._cache['price']

    def get_stress_return_up(self, n_sigma: float = 2.0) -> float:
        """P&L if forward moves up by n_sigma standard deviations."""
        T = max(self.time_to_expiry, 1.0 / 252)
        move = math.exp(n_sigma * self.volatility * math.sqrt(T)) - 1.0
        return self._stress_pnl(move)

    def get_stress_return_down(self, n_sigma: float = 2.0) -> float:
        """P&L if forward moves down by n_sigma standard deviations."""
        T = max(self.time_to_expiry, 1.0 / 252)
        move = math.exp(-n_sigma * self.volatility * math.sqrt(T)) - 1.0
        return self._stress_pnl(move)

    # ── convenience ────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"FX_Option({self.option_type.upper()} F={self.forward:.4f} "
            f"K={self.strike:.4f} T={self.time_to_expiry:.4f} "
            f"σ={self.volatility:.3%} r={self.domestic_rate:.3%})"
        )
