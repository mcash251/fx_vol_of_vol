"""
compute_expected_returns.py
═══════════════════════════
For every option × date in data.csv (where T > 1M remaining life),
compute the 1-month-forward expected return:

  P0  = Black-76 price TODAY  at (F0, K, T,    σ_SABR(T))
  P1  = Black-76 price in 1M  at (F1, K, T-1M, σ_SABR(T-1M))

  where:
    F1     = F0 × exp(-(rd - rf) / 12)   [today's curve, 1M shorter tenor]
    σ(T)   = SABR cube interp(date, ccy, T)   [current surface, aged T]
    σ(T-1M)= SABR cube interp(date, ccy, T-1M)[current surface, aged T-1M]

Expected return columns (both raw and delta-hedged):
  exp_pnl_usd     = P1 - P0               [$1M notional]
  exp_pnl_pct     = (P1-P0) / P0
  exp_pnl_dh_usd  = exp_pnl_usd - Δ0×(F1-F0)×N  [delta-hedged]
  exp_pnl_dh_pct  = exp_pnl_dh_usd / P0

Also decomposes into theta vs carry:
  theta_pnl       = P(F0, K, T-1M, σ(T-1M)) - P0  [fwd unchanged]
  carry_pnl       = exp_pnl_usd - theta_pnl        [due to F1 vs F0]

Output: expected_returns.csv  (~190K rows, ~35 columns)
"""
import numpy as np
import pandas as pd
from scipy.stats import norm
import sys, os, time, warnings

warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(__file__))
from sabr_cube_interp import SabrCube

# ── Config ────────────────────────────────────────────────────────────────────
DATA_CSV   = os.path.join(os.path.dirname(__file__), 'data.csv')
CUBE_CSV   = os.path.join(os.path.dirname(__file__), 'sabr_cube.csv')
OUT_CSV    = os.path.join(os.path.dirname(__file__), 'expected_returns.csv')
NOTIONAL   = 1_000_000
DT_1M      = 1.0 / 12          # 1 month in years
USD_BASE   = {'USDJPY', 'USDCAD'}

# ── Foreign short rate schedule (1M rate per ccy, approximate historical) ────
# Used only to compute F1 = F0 × exp(-(rd-rf)/12). The adjustment is small
# (< 0.5%/month) and second-order relative to vol and theta effects.
_RATE_SCHEDULES = {
    'EUR': [(2018,0.000),(2019,0.000),(2020,-0.005),(2021,-0.005),(2022,0.000),
            (2022.75,0.025),(2023,0.025),(2023.5,0.040),(2024,0.040),
            (2024.5,0.035),(2025,0.030),(2026,0.025)],
    'GBP': [(2018,0.005),(2019,0.0075),(2020,0.001),(2021,0.001),(2022,0.0025),
            (2022.5,0.0175),(2023,0.040),(2023.5,0.050),(2024,0.050),
            (2024.5,0.045),(2025,0.040),(2026,0.035)],
    'AUD': [(2018,0.015),(2019,0.015),(2020,0.0025),(2021,0.001),(2022,0.001),
            (2022.5,0.0175),(2023,0.035),(2023.5,0.0435),(2024,0.0435),
            (2024.5,0.0435),(2025,0.040),(2026,0.035)],
    'JPY': [(2018,-0.001),(2019,-0.001),(2020,-0.001),(2021,-0.001),(2022,-0.001),
            (2023,-0.001),(2024,0.001),(2024.5,0.003),(2025,0.005),(2026,0.005)],
    'CAD': [(2018,0.015),(2019,0.0175),(2020,0.0025),(2021,0.001),(2022,0.001),
            (2022.5,0.025),(2023,0.045),(2023.5,0.050),(2024,0.050),
            (2024.5,0.0375),(2025,0.030),(2026,0.025)],
}
_CCY_FOREIGN = {
    'EURUSD': 'EUR', 'GBPUSD': 'GBP', 'AUDUSD': 'AUD',
    'USDJPY': 'JPY', 'USDCAD': 'CAD',  # USD is domestic for these pairs
}

def _build_rate_lookup():
    """Pre-build {ccy: (years_arr, rates_arr)} for fast np.interp."""
    lut = {}
    for fc, sched in _RATE_SCHEDULES.items():
        yrs, rts = zip(*sched)
        lut[fc] = (np.array(yrs), np.array(rts))
    return lut

_RATE_LUT = _build_rate_lookup()

def get_rf(ccy: str, year_frac: float) -> float:
    """Foreign 1M short rate for a ccy pair at a given year fraction."""
    fc = _CCY_FOREIGN[ccy]
    yrs, rts = _RATE_LUT[fc]
    return float(np.interp(year_frac, yrs, rts))


# ── SABR vol (vectorised, beta=1) ─────────────────────────────────────────────
def sabr_vol(al, ro, nu, F, K, T):
    al, ro, nu, F, K, T = (np.asarray(x, float) for x in (al, ro, nu, F, K, T))
    be = 1.0
    atm = np.abs(F - K) < 1e-8 * np.maximum(F, 1e-10)
    lFK = np.where(atm, 0.0,
                   np.log(np.where(F > 0, F, 1e-10) / np.where(K > 0, K, 1e-10)))
    FKb = np.power(np.maximum(F * K, 1e-20), (1-be)/2)
    z   = nu / np.maximum(al, 1e-10) * FKb * lFK
    saf = np.abs(z) > 1e-10
    inn = np.sqrt(np.maximum(1 - 2*ro*z + z**2, 0)) + z - ro
    xz  = np.where(saf, np.log(np.maximum(inn, 1e-300) / (1 - ro + 1e-300)), 1.0)
    zxz = np.where(np.abs(xz) > 1e-12, z / xz, 1.0)
    D   = FKb * (1 + ((1-be)**2/24)*lFK**2 + ((1-be)**4/1920)*lFK**4)
    A   = np.where(atm,
                   al / np.maximum(F**(1-be), 1e-20),
                   al / np.maximum(D, 1e-20) * zxz)
    C   = 1 + T * (((1-be)**2 * al**2) / (24 * np.maximum(FKb**2, 1e-20))
                   + ro*be*nu*al / np.maximum(4*FKb, 1e-20)
                   + nu**2*(2-3*ro**2)/24)
    return np.maximum(A * C, 1e-6)


# ── Black-76 pricer (vectorised) ──────────────────────────────────────────────
def b76(F, K, T, sig, r, is_call, usd_base):
    """Returns (price_usd, delta_fwd).  price_usd accounts for USD-base pairs."""
    sqT = np.sqrt(np.maximum(T, 1e-10))
    d1  = np.where(sig * sqT > 1e-10,
                   (np.log(F / np.maximum(K, 1e-10)) + 0.5*sig**2*T) / (sig*sqT),
                   0.0)
    d2  = d1 - sig * sqT
    df  = np.exp(-r * T)
    Nc1, Nc2 = norm.cdf(d1), norm.cdf(d2)
    pr  = np.where(is_call,
                   df * (F*Nc1 - K*Nc2) * NOTIONAL,
                   df * (K*(1-Nc2) - F*(1-Nc1)) * NOTIONAL)
    dl  = np.where(is_call, Nc1, Nc1 - 1.0)
    # USD-base pairs (USDJPY, USDCAD): B76 gives price in foreign ccy → divide by F
    pr  = np.where(usd_base, pr / np.maximum(F, 1e-10), pr)
    return pr, dl


def b76_greeks(F, K, T, sig, r, is_call, usd_base):
    """Returns (price, delta, gamma, vega, theta) in USD."""
    sqT = np.sqrt(np.maximum(T, 1e-10))
    d1  = np.where(sig * sqT > 1e-10,
                   (np.log(F / np.maximum(K, 1e-10)) + 0.5*sig**2*T) / (sig*sqT),
                   0.0)
    d2  = d1 - sig * sqT
    df  = np.exp(-r * T)
    Nc1, Nc2   = norm.cdf(d1), norm.cdf(d2)
    npd1       = norm.pdf(d1)
    pr  = np.where(is_call,
                   df * (F*Nc1 - K*Nc2) * NOTIONAL,
                   df * (K*(1-Nc2) - F*(1-Nc1)) * NOTIONAL)
    dl  = np.where(is_call, Nc1, Nc1 - 1.0)
    gm  = df * npd1 / (F * sig * sqT + 1e-30) * NOTIONAL   # per unit F
    vg  = df * F * npd1 * sqT * NOTIONAL / 100              # per 1% vol move
    th  = (-(F * sig * npd1 * df / (2*sqT + 1e-30)
             + r * np.where(is_call,
                            df*(F*Nc1 - K*Nc2),
                            df*(K*(1-Nc2) - F*(1-Nc1)))
             ) * NOTIONAL / 252)                            # per 1 calendar day
    scale = np.where(usd_base, 1.0 / np.maximum(F, 1e-10), 1.0)
    return pr*scale, dl, gm*scale, vg*scale, th*scale


# ── Cube export ───────────────────────────────────────────────────────────────
def export_cube_csv():
    """Re-export sabr_cube.csv from fx.db so the cube always matches the DB
    (the shipped CSV was a stale synthetic-era snapshot)."""
    import sqlite3
    try:
        from config import db_path
    except ImportError:
        db_path = os.path.join(os.path.dirname(__file__), 'fx.db')
    conn = sqlite3.connect(db_path)
    cube = pd.read_sql_query(
        "SELECT date, ccy, pillar, T, alpha, beta, rho, nu, sigma_atm FROM sabr_cube", conn)
    conn.close()
    cube.to_csv(CUBE_CSV, index=False)
    print(f"sabr_cube.csv exported from fx.db ({len(cube):,} rows)")


# ── data.csv merge-back ───────────────────────────────────────────────────────
def update_data_csv(out: pd.DataFrame):
    """Write delta-hedged expected P&L into data.csv's expected_ret column,
    keyed by (dtYMD, option_id). Rows without a computed value (T <= 1M) get 0."""
    print("Merging expected_ret back into data.csv...")
    data = pd.read_csv(DATA_CSV)
    cols = list(data.columns)
    upd = out[['dtYMD', 'option_id', 'exp_pnl_dh_usd']].rename(
        columns={'exp_pnl_dh_usd': '_er_new'})
    data = data.merge(upd, on=['dtYMD', 'option_id'], how='left')
    data['expected_ret'] = data['_er_new'].fillna(0.0)
    data[cols].to_csv(DATA_CSV, index=False)
    n = int((data['_er_new'].notna()).sum())
    print(f"data.csv updated: expected_ret filled on {n:,} of {len(data):,} rows")


# ── Main computation ──────────────────────────────────────────────────────────
def run():
    t0 = time.time()
    export_cube_csv()
    cube = SabrCube(CUBE_CSV)
    print(f"SABR cube loaded ({time.time()-t0:.1f}s)")

    print("Loading data.csv...")
    df = pd.read_csv(DATA_CSV, usecols=[
        'currency','dtYMD','expiryYMD','option_id','option_type','strike',
        'term','fwd','domestic_rate','price','delta','gamma','vega','volga',
        'theta_b76','alpha','beta','rho','nu',
    ])

    # Filter: only T > 1M (so T-1M > 0)
    df = df[df['term'] > DT_1M + 1e-6].copy()
    df = df.dropna(subset=['fwd','strike','price'])
    print(f"  {len(df):,} rows after T>1M filter (of {len(pd.read_csv(DATA_CSV, usecols=['term'])):.0f} total)")

    # Derived fields
    df['date_dt']  = pd.to_datetime(df['dtYMD'].astype(str), format='%Y%m%d')
    df['year_frac'] = df['date_dt'].dt.year + (df['date_dt'].dt.month - 1) / 12.0
    df['is_call']  = (df['option_type'].str.lower() == 'call')
    df['usd_base'] = df['currency'].isin(USD_BASE)
    df['T1']       = df['term'] - DT_1M

    # ── Foreign rates → F1 ───────────────────────────────────────────────────
    print("Computing F1 (1M-shorter forward)...")
    rf_vals = np.array([
        get_rf(row.currency, row.year_frac)
        for row in df[['currency','year_frac']].itertuples(index=False)
    ])
    rd_vals = df['domestic_rate'].values
    # For USD-base pairs: domestic rate is the foreign ccy rate; rf is USD
    # For USD-quote pairs: rd is USD; rf is foreign ccy
    # In both cases: F1 = F0 × exp(-(rd-rf)/12)  [same sign convention]
    df['rf']   = rf_vals
    df['rd_rf'] = rd_vals - rf_vals
    df['F1']   = df['fwd'] * np.exp(-df['rd_rf'] * DT_1M)
    df['dF']   = df['F1'] - df['fwd']

    # ── SABR params at T and T-1M ────────────────────────────────────────────
    print("Interpolating SABR cube at T and T-1M...")
    al0 = np.empty(len(df)); ro0 = np.empty(len(df)); nu0 = np.empty(len(df))
    al1 = np.empty(len(df)); ro1 = np.empty(len(df)); nu1 = np.empty(len(df))

    for i, (date, ccy, T, T1) in enumerate(
            df[['dtYMD','currency','term','T1']].itertuples(index=False)):
        a, r, n    = cube.interp(int(date), ccy, float(T))
        al0[i], ro0[i], nu0[i] = a, r, n
        a1, r1, n1 = cube.interp(int(date), ccy, float(T1))
        al1[i], ro1[i], nu1[i] = a1, r1, n1

    df['al0'], df['ro0'], df['nu0'] = al0, ro0, nu0
    df['al1'], df['ro1'], df['nu1'] = al1, ro1, nu1

    # ── Compute vols ─────────────────────────────────────────────────────────
    print("Computing SABR vols...")
    F0  = df['fwd'].values
    F1  = df['F1'].values
    K   = df['strike'].values
    T   = df['term'].values
    T1  = df['T1'].values
    rd  = df['domestic_rate'].values
    ic  = df['is_call'].values
    ub  = df['usd_base'].values

    sig0 = sabr_vol(al0, ro0, nu0, F0, K, T)
    sig1 = sabr_vol(al1, ro1, nu1, F1, K, T1)

    # ── Price at T (P0) and T-1M (P1) ────────────────────────────────────────
    print("Pricing options at T and T-1M...")
    P0, D0, G0, V0, Th0 = b76_greeks(F0, K, T,  sig0, rd, ic, ub)
    P1, D1, G1, V1, Th1 = b76_greeks(F1, K, T1, sig1, rd, ic, ub)

    # Theta-only price (F unchanged, only T rolls): isolates pure time decay
    P_theta, _, _, _, _ = b76_greeks(F0, K, T1, sig1, rd, ic, ub)

    # ── Expected return metrics ───────────────────────────────────────────────
    exp_pnl        = P1 - P0
    # Delta-hedge P&L: for USD-quote pairs, hedge = delta × ΔF × N
    #                  for USD-base pairs: hedge ÷ F0 already embedded in delta
    hedge_adj      = D0 * df['dF'].values * NOTIONAL * np.where(ub, 1.0/np.maximum(F0,1e-10), 1.0)
    exp_pnl_dh     = exp_pnl - hedge_adj
    theta_pnl      = P_theta - P0          # pure time / vol-roll component (F fixed)
    carry_pnl      = exp_pnl - theta_pnl  # from forward move F0→F1

    safe_p0 = np.where(P0 > 1.0, P0, np.nan)
    exp_ret        = exp_pnl / safe_p0
    exp_ret_dh     = exp_pnl_dh / safe_p0

    # ── Assemble output ───────────────────────────────────────────────────────
    out = df[[
        'dtYMD','expiryYMD','currency','option_id','option_type','strike',
        'term','T1','fwd','F1','dF','domestic_rate','rf','rd_rf',
        'al0','ro0','nu0','al1','ro1','nu1',
    ]].copy()

    out['sigma0']         = sig0.round(6)
    out['sigma1']         = sig1.round(6)
    out['d_sigma']        = (sig1 - sig0).round(6)   # vol roll-down (negative = vol declines)

    out['price0_usd']     = P0.round(4)
    out['price1_usd']     = P1.round(4)
    out['delta0']         = D0.round(6)
    out['delta1']         = D1.round(6)
    out['gamma0']         = G0.round(6)
    out['vega0']          = V0.round(4)
    out['theta0_daily']   = Th0.round(4)              # $/day theta

    out['exp_pnl_usd']    = exp_pnl.round(4)
    out['exp_pnl_pct']    = exp_ret.round(6)
    out['exp_pnl_dh_usd'] = exp_pnl_dh.round(4)
    out['exp_pnl_dh_pct'] = exp_ret_dh.round(6)
    out['theta_pnl_usd']  = theta_pnl.round(4)       # pure theta + vol roll-down
    out['carry_pnl_usd']  = carry_pnl.round(4)       # from forward carry

    out.to_csv(OUT_CSV, index=False)

    update_data_csv(out)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.1f}s - {len(out):,} rows -> {OUT_CSV}")
    print(f"File size: {os.path.getsize(OUT_CSV)/1e6:.1f} MB")

    # Quick summary stats
    print("\n=== Expected return summary (per option per day, $1M notional) ===")
    for ccy, g in out.groupby('currency'):
        ep = g['exp_pnl_usd'].dropna()
        eh = g['exp_pnl_dh_usd'].dropna()
        print(f"  {ccy}:  raw mu=${ep.mean():>8,.0f}  sd=${ep.std():>8,.0f}  "
              f"| dh mu=${eh.mean():>8,.0f}  sd=${eh.std():>8,.0f}")

    print("\n=== By term bucket ===")
    out['term_bucket'] = pd.cut(out['term'],
        bins=[1/12, 2/12, 3/12, 4/12, 6/12, 1.0],
        labels=['1-2M','2-3M','3-4M','4-6M','>6M'])
    for tb, g in out.groupby('term_bucket', observed=True):
        ep = g['exp_pnl_usd'].dropna()
        er = g['exp_pnl_pct'].dropna()
        print(f"  {tb}:  mu_pnl=${ep.mean():>8,.0f}  mu_ret={er.mean():>+.3%}  n={len(g):,}")

    return out


if __name__ == '__main__':
    run()
