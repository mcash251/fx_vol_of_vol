"""SABR (beta=1, lognormal) for FX vol surfaces.

Calibrates (alpha, rho, nu) to the standard FX quote triplet:
ATM (delta-neutral straddle), 25d risk reversal, 25d butterfly.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

BETA = 1.0


def hagan_vol(F, K, T, alpha, rho, nu):
    """Hagan lognormal implied vol, beta = 1."""
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    logFK = np.log(F / K)
    corr = 1.0 + (0.25 * rho * nu * alpha + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2) * T
    z = (nu / alpha) * logFK
    # x(z) with safe handling near z -> 0
    eps = 1e-12
    small = np.abs(z) < 1e-7
    xz = np.where(
        small,
        1.0 - 0.5 * rho * z,  # expansion of z/x(z) inverse handled below
        np.log((np.sqrt(1.0 - 2.0 * rho * z + z ** 2) + z - rho) / (1.0 - rho + eps)),
    )
    ratio = np.where(small, 1.0 / (1.0 - 0.5 * rho * z), z / np.where(np.abs(xz) < eps, eps, xz))
    return alpha * ratio * corr


def atm_vol(T, alpha, rho, nu):
    return alpha * (1.0 + (0.25 * rho * nu * alpha + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2) * T)


def alpha_from_atm(sig_atm, T, rho, nu):
    """Invert ATM expansion for alpha (cubic in alpha; Newton from alpha=sig)."""
    a = sig_atm
    for _ in range(20):
        f = atm_vol(T, a, rho, nu) - sig_atm
        df = 1.0 + (0.5 * rho * nu * a + (2.0 - 3.0 * rho ** 2) / 24.0 * nu ** 2) * T
        step = f / df
        a -= step
        if abs(step) < 1e-14:
            break
    return max(a, 1e-6)


def strike_atm_dns(F, T, sig):
    """Delta-neutral straddle strike."""
    return F * np.exp(0.5 * sig ** 2 * T)


def strike_from_delta(F, T, delta, is_call, params, n_iter=6):
    """Strike for a given (spot, unadjusted) Black delta, smile-consistent."""
    alpha, rho, nu = params
    sig = atm_vol(T, alpha, rho, nu)
    for _ in range(n_iter):
        # call: N(d1)=delta -> d1=ppf(delta); put: N(d1)=1-delta -> d1=-ppf(delta)
        d1 = norm.ppf(delta) if is_call else -norm.ppf(delta)
        K = F * np.exp(np.clip(0.5 * sig ** 2 * T - sig * np.sqrt(T) * d1, -3, 3))
        sig = float(np.clip(hagan_vol(F, K, T, alpha, rho, nu), 1e-4, 3.0))
    return K, sig


def quotes_from_params(F, T, alpha, rho, nu):
    """Produce (atm, rr25, bf25) market quotes implied by SABR params."""
    sig_atm = atm_vol(T, alpha, rho, nu)
    _, sc = strike_from_delta(F, T, 0.25, True, (alpha, rho, nu))
    _, sp = strike_from_delta(F, T, 0.25, False, (alpha, rho, nu))
    rr = sc - sp
    bf = 0.5 * (sc + sp) - sig_atm
    return sig_atm, rr, bf


def calibrate(F, T, sig_atm, rr25, bf25, x0=None):
    """Fit (alpha, rho, nu) to ATM / 25d RR / 25d BF quotes."""
    tgt_c = sig_atm + bf25 + 0.5 * rr25
    tgt_p = sig_atm + bf25 - 0.5 * rr25

    def resid(x):
        rho, nu = np.tanh(x[0]), np.exp(x[1])
        alpha = alpha_from_atm(sig_atm, T, rho, nu)
        _, sc = strike_from_delta(F, T, 0.25, True, (alpha, rho, nu), n_iter=4)
        _, sp = strike_from_delta(F, T, 0.25, False, (alpha, rho, nu), n_iter=4)
        return [sc - tgt_c, sp - tgt_p]

    starts = []
    if x0 is not None:
        starts.append(x0)
    nu0 = max(np.sqrt(max(bf25, 1e-5) * 24.0 * sig_atm / T) if T > 0 else 0.5, 0.05)
    rho0 = np.clip(rr25 / max(4 * bf25 + 1e-4, 1e-4) * 0.5, -0.9, 0.9)
    starts.append([np.arctanh(np.clip(rho0, -0.95, 0.95)), np.log(min(max(nu0, 0.05), 5.0))])
    for rr_g in (-0.3, 0.0, 0.3):
        for nu_g in (0.4, 0.9, 1.6):
            starts.append([np.arctanh(rr_g), np.log(nu_g)])

    best, best_cost = None, np.inf
    for s in starts:
        try:
            sol = least_squares(resid, s, method="lm", xtol=1e-12, ftol=1e-12)
        except Exception:
            continue
        c = float(np.sum(np.asarray(sol.fun) ** 2))
        if c < best_cost and abs(np.tanh(sol.x[0])) < 0.999:
            best, best_cost = sol, c
        if best_cost < 1e-14:
            break
    if best is None:
        return sig_atm, 0.0, 0.5
    rho, nu = float(np.tanh(best.x[0])), float(np.exp(best.x[1]))
    alpha = alpha_from_atm(sig_atm, T, rho, nu)
    return alpha, rho, nu
