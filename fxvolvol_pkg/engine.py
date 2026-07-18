"""Backtest engine: short implied vol-of-vol (SABR nu) vs realized vol-of-vol.

Structure per pair:
  A  short 25d strangle, belly tenor T1         (volga source)
  B  long  ATM straddle,  belly tenor T1        (vega neutralizer)
  C  ATM straddle, short tenor T0               (gamma neutralizer)
  D  (optional) 25d risk reversal, tenor T1     (vanna neutralizer)
Weights solved so portfolio vega = gamma = (vanna) = 0, then scaled to a
volga target. Delta hedged daily with forwards; greeks re-trued on breach
or scheduled roll. Costs = half bid/ask vol spread x leg vega + fwd costs.
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

import sabr
from market import TENOR_YEARS

# ---- typical FX vol bid/ask (full width, vol points) by tenor; wings 1.5x ----
VOL_WIDTH = {"1W": 0.0020, "2W": 0.0015, "1M": 0.0010, "2M": 0.0009,
             "3M": 0.00075, "6M": 0.0006, "1Y": 0.0005}
WING_MULT = 1.5      # 25d wings
WING_MULT_10D = 2.0  # 10d wings
FWD_COST_BP = 0.5          # per unit notional traded on delta hedge
VOLGA_TARGET = 5_000.0      # $ per (vol pt)^2, per pair
NOTIONAL_BASE = 10_000_000  # capital base per pair for return normalization


def black(F, K, T, sig, is_call):
    if T <= 0:
        pay = np.maximum(F - K, 0.0) if is_call else np.maximum(K - F, 0.0)
        return pay
    st = sig * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * st ** 2) / st
    d2 = d1 - st
    if is_call:
        return F * norm.cdf(d1) - K * norm.cdf(d2)
    return K * norm.cdf(-d2) - F * norm.cdf(-d1)


class Surface:
    """SABR params per quoted tenor + interpolation in T (linear in alpha,rho,nu)."""

    def __init__(self, F, Ts, params):
        self.F = F
        self.Ts = np.asarray(Ts)
        self.params = np.asarray(params)  # (n,3)

    def p(self, T):
        T = max(T, 1e-4)
        a = np.interp(T, self.Ts, self.params[:, 0])
        r = np.interp(T, self.Ts, self.params[:, 1])
        n = np.interp(T, self.Ts, self.params[:, 2])
        return a, r, n

    def vol(self, K, T, F=None, atm_bump=0.0):
        a, r, n = self.p(T)
        a = a * (1.0 + atm_bump)  # relative bump to alpha ~ parallel ATM bump
        return float(sabr.hagan_vol(self.F if F is None else F, K, T, a, r, n))


def price_leg(leg, surf, F, t_now, atm_bump=0.0):
    T = max((leg["expiry"] - t_now) / 252.0, 0.0)
    tot = 0.0
    for K, is_call, qty in leg["opts"]:
        sig = surf.vol(K, max(T, 1e-4), F=F, atm_bump=atm_bump) if T > 0 else 0.15
        tot += qty * black(F, K, T, sig, is_call)
    return tot


def greeks(leg, surf, F, t_now):
    """Numerical: delta, cash gamma (1% move), vega (per vol pt), volga, vanna."""
    dF = 0.001 * F
    dv = 0.01  # 1% relative alpha bump ~ 1% relative vol
    p0 = price_leg(leg, surf, F, t_now)
    pu, pd_ = price_leg(leg, surf, F + dF, t_now), price_leg(leg, surf, F - dF, t_now)
    pvu, pvd = price_leg(leg, surf, F, t_now, dv), price_leg(leg, surf, F, t_now, -dv)
    pc = price_leg(leg, surf, F + dF, t_now, dv)
    a0 = surf.p(0.25)[0]
    dvol = a0 * dv  # absolute vol bump size
    delta = (pu - pd_) / (2 * dF)
    gamma = (pu - 2 * p0 + pd_) / dF ** 2
    cash_gamma = 0.5 * gamma * (0.01 * F) ** 2
    vega = (pvu - pvd) / (2 * dvol) * 0.01          # per vol point
    volga = (pvu - 2 * p0 + pvd) / dvol ** 2 * 1e-4  # per (vol pt)^2
    vanna = ((pc - pu) - (pvu - p0)) / (dF * dvol) * 0.01 * (0.01 * F)  # $ per (1% spot x 1 vol)
    return np.array([delta, cash_gamma, vega, volga, vanna]), p0


def make_legs(surf, t_now, T1, T0, F, wing_delta=0.25):
    a1, r1, n1 = surf.p(TENOR_YEARS[T1])
    a0_, r0, n0 = surf.p(TENOR_YEARS[T0])
    Kc, _ = sabr.strike_from_delta(F, TENOR_YEARS[T1], wing_delta, True, (a1, r1, n1))
    Kp, _ = sabr.strike_from_delta(F, TENOR_YEARS[T1], wing_delta, False, (a1, r1, n1))
    Ka1 = sabr.strike_atm_dns(F, TENOR_YEARS[T1], sabr.atm_vol(TENOR_YEARS[T1], a1, r1, n1))
    Ka0 = sabr.strike_atm_dns(F, TENOR_YEARS[T0], sabr.atm_vol(TENOR_YEARS[T0], a0_, r0, n0))
    e1 = t_now + int(round(TENOR_YEARS[T1] * 252))
    e0 = t_now + int(round(TENOR_YEARS[T0] * 252))
    A = {"name": "strangle25_T1", "tenor": T1, "expiry": e1, "wing": True,
         "opts": [(Kc, True, 1.0), (Kp, False, 1.0)], "wd": wing_delta}
    B = {"name": "atm_straddle_T1", "tenor": T1, "expiry": e1, "wing": False,
         "opts": [(Ka1, True, 1.0), (Ka1, False, 1.0)]}
    C = {"name": "atm_straddle_T0", "tenor": T0, "expiry": e0, "wing": False,
         "opts": [(Ka0, True, 1.0), (Ka0, False, 1.0)]}
    D = {"name": "rr_T1", "tenor": T1, "expiry": e1, "wing": True,
         "opts": [(Kc, True, 1.0), (Kp, False, -1.0)], "wd": wing_delta}
    return [A, B, C, D]


def solve_weights(G, hedge_vanna):
    """G: rows = legs (A,B,C,D), cols = (delta, cashgamma, vega, volga, vanna).
    Constraints: vega=0, gamma=0 (+ vanna=0). Short 1 unit of strangle A,
    then scale so volga = -VOLGA_TARGET."""
    idx = [2, 1] + ([4] if hedge_vanna else [])      # vega, gamma (, vanna)
    legs = [1, 2] + ([3] if hedge_vanna else [])      # B, C (, D)
    A_mat = G[np.ix_(legs, idx)].T
    b = G[0, idx]  # with w_A = -1 fixed: sum_i w_i g_i = -w_A g_A = +g_A
    w = np.linalg.solve(A_mat, b)
    weights = np.zeros(4)
    weights[0] = -1.0
    for k, li in enumerate(legs):
        weights[li] = w[k]
    volga = weights @ G[:, 3]
    scale = -VOLGA_TARGET / volga if volga != 0 else 0.0
    return weights * scale


def trade_cost(legs, weights, surf, F, t_now):
    cost = 0.0
    for leg, w in zip(legs, weights):
        if w == 0.0:
            continue
        g, _ = greeks(leg, surf, F, t_now)
        wm = 1.0
        if leg["wing"]:
            wm = WING_MULT_10D if leg.get("wd", 0.25) <= 0.15 else WING_MULT
        width = VOL_WIDTH.get(leg["tenor"], 0.002) * wm
        cost += abs(w) * abs(g[2]) * (width * 100) / 2.0  # vega is per vol pt
    return cost


def calibrate_pair(df_pair):
    """Calibrate SABR per day/tenor once; reuse across strategy configs."""
    dates = df_pair["date"].unique()
    piv = {ten: df_pair[df_pair.tenor == ten].set_index("date") for ten in df_pair.tenor.unique()}
    tens = sorted(df_pair.tenor.unique(), key=lambda t: TENOR_YEARS[t])
    Ts = [TENOR_YEARS[t] for t in tens]
    surfs, atm1m, x_prev = {}, {}, {}
    for d in dates:
        F = float(piv[tens[0]].loc[d, "spot"])
        params = []
        for ten in tens:
            row = piv[ten].loc[d]
            try:
                p = sabr.calibrate(F, TENOR_YEARS[ten], row.atm, row.rr25, row.bf25,
                                   x0=x_prev.get(ten))
                x_prev[ten] = [np.arctanh(np.clip(p[1], -0.95, 0.95)), np.log(p[2])]
            except Exception:
                p = (row.atm, 0.0, 0.5)
            params.append(p)
        surfs[d] = Surface(F, Ts, params)
        atm1m[d] = {ten: float(piv[ten].loc[d, "atm"]) for ten in tens}
    return dates, surfs, atm1m


def backtest_pair(df_pair, T1="3M", T0="1M", hedge_vanna=False, wing_delta=0.25,
                  roll_bd=21, vega_breach=0.25, gamma_breach=0.25,
                  z_entry=None, gap_min=0.0, rv_window=63, calib=None):
    """Run one pair. Returns daily P&L dataframe."""
    if calib is None:
        calib = calibrate_pair(df_pair)
    dates, surfs, atm1m = calib
    nu_belly = {d: surfs[d].p(TENOR_YEARS[T1])[2] for d in dates}

    ser_atm = pd.Series({d: v[T1] for d, v in atm1m.items()}).sort_index()
    rv_vov = np.log(ser_atm).diff().rolling(rv_window).std() * np.sqrt(252)
    ser_nu = pd.Series(nu_belly).sort_index()
    gap = ser_nu - rv_vov
    gz = (gap - gap.rolling(252, min_periods=126).mean()) / gap.rolling(252, min_periods=126).std()

    recs = []
    port = None
    start = rv_window + 5
    for i in range(start, len(dates)):
        d = dates[i]
        dprev = dates[i - 1]
        surf, F = surfs[d], surfs[d].F
        pnl = cost = 0.0
        c_open = c_retrue = c_unwind = c_delta = 0.0
        g_now = np.zeros(5)

        if port is not None:
            v_now = port["cash"] + sum(w * price_leg(l, surf, F, i)
                                       for l, w in zip(port["legs"], port["w"]))
            Fp = surfs[dprev].F
            pnl = (v_now - port["value"]) + port["hedge"] * (F - Fp)
            port["value"] = v_now
            # settle any legs expiring today into cash; drop them from the book
            live = [k for k, l in enumerate(port["legs"]) if l["expiry"] > i]
            if len(live) < len(port["legs"]):
                for k, l in enumerate(port["legs"]):
                    if l["expiry"] <= i:
                        port["cash"] += port["w"][k] * price_leg(l, surf, F, i)
                port["legs"] = [port["legs"][k] for k in live]
                port["w"] = port["w"][live]
                if len(port["legs"]) == 0 or port["legs"][0]["name"] != "strangle25_T1":
                    port = None  # wings gone -> book is done

        if port is not None:
            g_now = sum(w * greeks(l, surf, F, i)[0] for l, w in zip(port["legs"], port["w"]))
            new_hedge = -g_now[0]
            c_delta = abs(new_hedge - port["hedge"]) * FWD_COST_BP * 1e-4 * F
            cost += c_delta
            port["hedge"] = new_hedge

            near_expiry = (port["legs"][0]["expiry"] - i) <= 5
            ref = port["ref_vega"]
            breach = (abs(g_now[2]) > vega_breach * ref) or (abs(g_now[1]) > gamma_breach * ref)
            if near_expiry:
                c_unwind = trade_cost(port["legs"], port["w"], surf, F, i)  # unwind (vega mostly decayed)
                cost += c_unwind
                port = None
            elif breach and i - port.get("last_retrue", -99) >= 5:
                # re-true vega & gamma with ATM legs ONLY (cheap); wings untouched.
                # Guard against collinearity of the two straddles near expiry.
                e1 = port["legs"][0]["expiry"]
                T1_rem = max((e1 - i) / 252.0, 5 / 252.0)
                T0_use = min(TENOR_YEARS[T0], 0.5 * T1_rem)
                a1, r1, n1 = surf.p(T1_rem)
                Kb = sabr.strike_atm_dns(F, T1_rem, sabr.atm_vol(T1_rem, a1, r1, n1))
                a0_, r0, n0 = surf.p(T0_use)
                Ka0 = sabr.strike_atm_dns(F, T0_use, sabr.atm_vol(T0_use, a0_, r0, n0))
                Bn = {"name": "retrue_atm_T1", "tenor": T1, "expiry": e1, "wing": False,
                      "opts": [(Kb, True, 1.0), (Kb, False, 1.0)]}
                Cn = {"name": "retrue_atm_T0", "tenor": T0, "expiry": i + max(int(round(T0_use * 252)), 3),
                      "wing": False, "opts": [(Ka0, True, 1.0), (Ka0, False, 1.0)]}
                gB, _ = greeks(Bn, surf, F, i)
                gC, _ = greeks(Cn, surf, F, i)
                M = np.array([[gB[2], gC[2]], [gB[1], gC[1]]])
                ok = False
                if np.linalg.cond(M) < 1e4:
                    wbc = np.linalg.solve(M, -np.array([g_now[2], g_now[1]]))
                    cap = 4.0 * abs(port["w"][0])
                    if np.isfinite(wbc).all() and np.abs(wbc).max() < cap:
                        c_retrue = (abs(wbc[0]) * abs(gB[2]) * VOL_WIDTH.get(T1, 0.002) * 100 / 2
                                    + abs(wbc[1]) * abs(gC[2]) * VOL_WIDTH.get(T0, 0.002) * 100 / 2)
                        cost += c_retrue
                        port["legs"] += [Bn, Cn]
                        port["w"] = np.append(port["w"], wbc)
                        port["value"] += wbc[0] * price_leg(Bn, surf, F, i) + wbc[1] * price_leg(Cn, surf, F, i)
                        g_now = g_now + wbc[0] * gB + wbc[1] * gC
                        port["hedge"] = -g_now[0]
                        port["last_retrue"] = i
                        ok = True
                if not ok:
                    # ill-conditioned: full unwind, will re-open next signal day
                    c_unwind = trade_cost(port["legs"], port["w"], surf, F, i)
                    cost += c_unwind
                    port = None

        g_ok = gap.loc[d] > gap_min
        z_ok = True if z_entry is None else (not np.isnan(gz.loc[d]) and gz.loc[d] > z_entry)
        signal_on = bool(g_ok and z_ok)
        if port is None and signal_on:
            legs = make_legs(surf, i, T1, T0, F, wing_delta=wing_delta)
            G = np.array([greeks(l, surf, F, i)[0] for l in legs])
            try:
                w = solve_weights(G, hedge_vanna)
            except np.linalg.LinAlgError:
                w = np.zeros(4)
            if np.isfinite(w).all() and np.abs(w).max() < 5e9:
                c_open = trade_cost(legs, w, surf, F, i)
                cost += c_open
                value = sum(wi * price_leg(l, surf, F, i) for l, wi in zip(legs, w))
                g0 = (w[:, None] * G).sum(axis=0)
                port = {"legs": list(legs), "w": np.array(w, dtype=float), "value": value,
                        "cash": 0.0, "hedge": -g0[0], "ref_vega": abs(w[0]) * abs(G[0, 2])}
                g_now = g0

        recs.append({"date": d, "pnl": pnl - cost, "gross_pnl": pnl, "cost": cost,
                     "c_open": c_open, "c_retrue": c_retrue, "c_unwind": c_unwind, "c_delta": c_delta,
                     "nu_imp": ser_nu.loc[d], "rv_vov": rv_vov.loc[d],
                     "in_pos": port is not None,
                     "delta": g_now[0], "cash_gamma": g_now[1], "vega": g_now[2],
                     "volga": g_now[3], "vanna": g_now[4]})
    out = pd.DataFrame(recs).set_index("date")
    out["ret"] = out["pnl"] / NOTIONAL_BASE
    return out


def perf_stats(pnl_ser):
    mu, sd = pnl_ser.mean(), pnl_ser.std()
    sharpe = mu / sd * np.sqrt(252) if sd > 0 else 0.0
    eq = pnl_ser.cumsum()
    dd = (eq - eq.cummax()).min()
    return {"ann_pnl_$": mu * 252, "ann_vol_$": sd * np.sqrt(252),
            "sharpe": sharpe, "max_dd_$": dd, "hit": (pnl_ser > 0).mean()}
