"""Market data: load user's database extract, or generate synthetic FX vol surfaces.

Expected CSV schema (long format), one row per (date, pair, tenor):
    date, pair, tenor, spot, fwd, atm, rr25, bf25
- tenor in {"1W","2W","1M","2M","3M","6M","1Y", ...}
- atm/rr25/bf25 in vol points (e.g. 8.5 means 8.5%) or decimals; auto-detected.
"""
import numpy as np
import pandas as pd

TENOR_YEARS = {"1W": 7 / 365, "2W": 14 / 365, "1M": 1 / 12, "2M": 2 / 12,
               "3M": 0.25, "6M": 0.5, "9M": 0.75, "1Y": 1.0}


def load_database(path):
    df = pd.read_csv(path, parse_dates=["date"])
    req = {"date", "pair", "tenor", "spot", "atm", "rr25", "bf25"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"Database missing columns: {missing}")
    if "fwd" not in df.columns:
        df["fwd"] = df["spot"]
    # auto-detect vol units
    if df["atm"].median() > 1.0:
        for c in ("atm", "rr25", "bf25"):
            df[c] = df[c] / 100.0
    df["T"] = df["tenor"].map(TENOR_YEARS)
    return df.sort_values(["pair", "date", "T"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Synthetic generator: joint dynamics of spot, ATM vol, skew, and vol-of-vol
# with an embedded implied-vs-realized vol-of-vol premium (for demonstration).
# ---------------------------------------------------------------------------
PAIR_CFG = {
    #            spot0   lr_vol  rho_bar  volvol_base  premium
    "EURUSD": (1.10, 0.080, -0.05, 0.90, 1.30),
    "USDJPY": (145.0, 0.095, -0.35, 1.05, 1.35),
    "GBPUSD": (1.27, 0.090, -0.15, 0.95, 1.25),
    "AUDUSD": (0.66, 0.105, -0.25, 1.00, 1.28),
    "USDCAD": (1.36, 0.070, 0.10, 0.85, 1.22),
    "USDCHF": (0.88, 0.085, 0.05, 0.95, 1.30),
}
TENORS = ["1W", "1M", "3M", "6M"]


def _simulate_pair(rng, n_days, cfg):
    spot0, lr_vol, rho_bar, vv_base, prem = cfg
    dt = 1.0 / 252.0
    # regime-switching realized vol-of-vol level (calm / stressed)
    stress = np.zeros(n_days)
    p_on, p_off = 0.006, 0.04
    s = 0.0
    for t in range(n_days):
        if s == 0.0 and rng.random() < p_on:
            s = 1.0
        elif s == 1.0 and rng.random() < p_off:
            s = 0.0
        stress[t] = s
    vv_real = vv_base * (0.7 + 0.9 * stress)          # true vol-of-vol of ATM vol

    lnv = np.log(lr_vol) * np.ones(n_days)             # log ATM 1M vol, OU
    kappa = 4.0
    z = rng.standard_normal(n_days)
    for t in range(1, n_days):
        lnv[t] = lnv[t - 1] + kappa * (np.log(lr_vol) + 0.35 * stress[t] - lnv[t - 1]) * dt \
                 + vv_real[t] * np.sqrt(dt) * z[t]
    vol1m = np.exp(lnv)

    spot = np.empty(n_days); spot[0] = spot0
    zs = rng.standard_normal(n_days)
    corr = rho_bar
    for t in range(1, n_days):
        eps = corr * z[t] + np.sqrt(1 - corr ** 2) * zs[t]
        spot[t] = spot[t - 1] * np.exp(-0.5 * vol1m[t] ** 2 * dt + vol1m[t] * np.sqrt(dt) * eps)

    # implied SABR nu quoted at a premium to true vol-of-vol, mildly noisy
    ar = np.zeros(n_days)
    for t in range(1, n_days):
        ar[t] = 0.97 * ar[t - 1] + 0.03 * rng.standard_normal()
    nu_imp_1m = vv_real * prem * np.exp(0.25 * ar)

    # skew (rho) slowly varying
    rho_t = np.clip(rho_bar + 0.15 * np.convolve(rng.standard_normal(n_days),
                                                 np.ones(60) / 60, mode="same"), -0.85, 0.85)
    return spot, vol1m, nu_imp_1m, rho_t, vv_real


def generate_synthetic(n_years=8, seed=7):
    from sabr import quotes_from_params, alpha_from_atm
    rng = np.random.default_rng(seed)
    n_days = int(252 * n_years)
    dates = pd.bdate_range("2017-01-02", periods=n_days)
    rows, truth = [], []
    for pair, cfg in PAIR_CFG.items():
        spot, vol1m, nu1m, rho_t, vv_real = _simulate_pair(rng, n_days, cfg)
        for i, d in enumerate(dates):
            if i % 1 != 0:
                continue
            for ten in TENORS:
                T = TENOR_YEARS[ten]
                # term structure: vol blends to long-run
                w = min(T / 0.5, 1.0)
                sig = vol1m[i] * (1 - 0.35 * w) + cfg[1] * 0.35 * w
                # realized VoV of this tenor's quoted ATM is damped by the blend;
                # implied nu quotes at a premium to that (tenor-consistent edge)
                damp = vol1m[i] * (1 - 0.35 * w) / sig
                nu = nu1m[i] * damp
                alpha = alpha_from_atm(sig, T, rho_t[i], nu)
                a, rr, bf = quotes_from_params(spot[i], T, alpha, rho_t[i], nu)
                rows.append((d, pair, ten, spot[i], spot[i], a, rr, bf))
        truth.append(pd.DataFrame({"date": dates, "pair": pair, "vv_real_true": vv_real}))
    df = pd.DataFrame(rows, columns=["date", "pair", "tenor", "spot", "fwd", "atm", "rr25", "bf25"])
    df["T"] = df["tenor"].map(TENOR_YEARS)
    return df.sort_values(["pair", "date", "T"]).reset_index(drop=True), pd.concat(truth)
