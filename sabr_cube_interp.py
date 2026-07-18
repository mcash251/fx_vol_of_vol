"""
sabr_cube_interp.py
═══════════════════
SABR vol cube: pillar params at 1M/2M/3M/6M per (date, ccy),
with total-variance interpolation for any target maturity T.

Usage
-----
    from sabr_cube_interp import SabrCube
    cube = SabrCube('sabr_cube.csv')
    al, ro, nu = cube.interp(date=20180103, ccy='EURUSD', T=0.083)

Interpolation method
--------------------
  rho, nu  : linear in T between surrounding pillars
  alpha    : total-variance method
               V(T) = σ²_ATM × T  interpolated linearly
               α(T) = alpha_from_atm(√(V/T), ρ(T), ν(T), T)
  Extrapolation: flat (nearest pillar) at both ends.
"""
import numpy as np
import pandas as pd
from functools import lru_cache


def sabr_atm_vol(alpha, rho, nu, T):
    """ATM SABR vol (beta=1 approximation): σ ≈ α × (1 + T·ν²(2-3ρ²)/24)"""
    C = 1.0 + T * (nu**2 * (2 - 3*rho**2) / 24.0)
    return max(alpha * C, 1e-8)


def alpha_from_atm_vol(sigma_atm, rho, nu, T):
    """Invert sabr_atm_vol: recover α given σ_ATM, ρ, ν, T."""
    C = 1.0 + T * (nu**2 * (2 - 3*rho**2) / 24.0)
    return max(sigma_atm / max(C, 1e-10), 1e-8)


class SabrCube:
    """
    SABR parameter cube with total-variance term-structure interpolation.
    
    Pillar columns in CSV: date, ccy, pillar, T, alpha, rho, nu, sigma_atm
    """
    def __init__(self, csv_path: str):
        df = pd.read_csv(csv_path)
        # Index: {(date, ccy): sorted DataFrame of pillar rows}
        self._groups: dict = {}
        for (date, ccy), g in df.groupby(['date', 'ccy']):
            self._groups[(int(date), ccy)] = g.sort_values('T').reset_index(drop=True)

    @lru_cache(maxsize=65536)
    def interp(self, date: int, ccy: str, T: float) -> tuple:
        """
        Return (alpha, rho, nu) for (date, ccy, T).
        T in years. Uses total-variance interpolation for alpha.
        """
        g = self._groups.get((date, ccy))
        if g is None:
            raise KeyError(f"No cube entry for ({date}, {ccy})")

        Ts    = g['T'].values
        sigms = g['sigma_atm'].values
        ros   = g['rho'].values
        nus   = g['nu'].values

        # Extrapolate flat at boundaries
        T_clamped = float(np.clip(T, Ts[0], Ts[-1]))

        if T_clamped <= Ts[0]:
            return (float(g['alpha'].iloc[0]),
                    float(ros[0]),
                    float(nus[0]))
        if T_clamped >= Ts[-1]:
            return (float(g['alpha'].iloc[-1]),
                    float(ros[-1]),
                    float(nus[-1]))

        # Find surrounding pillars
        i = int(np.searchsorted(Ts, T_clamped)) - 1
        i = min(i, len(Ts) - 2)
        T1, T2 = Ts[i], Ts[i+1]
        lam = (T_clamped - T1) / (T2 - T1)   # ∈ [0, 1]

        # ── rho, nu: linear ──────────────────────────────────────────────────
        ro = float(ros[i] + lam * (ros[i+1] - ros[i]))
        nu = float(nus[i] + lam * (nus[i+1] - nus[i]))
        ro = float(np.clip(ro, -0.999, 0.999))
        nu = max(nu, 0.01)

        # ── alpha: total-variance interpolation ──────────────────────────────
        #   V = σ²_ATM × T   (no-arb condition: V must be monotone in T)
        TV1 = sigms[i]**2   * T1
        TV2 = sigms[i+1]**2 * T2
        TV  = TV1 + lam * (TV2 - TV1)
        sigma_atm_T = float(np.sqrt(max(TV / T_clamped, 1e-10)))
        al = alpha_from_atm_vol(sigma_atm_T, ro, nu, T_clamped)

        return (al, ro, nu)

    def interp_array(self, date: int, ccy: str, T_arr) -> tuple:
        """Vectorised version: returns (al_arr, ro_arr, nu_arr)."""
        results = [self.interp(date, ccy, float(T)) for T in T_arr]
        als = np.array([r[0] for r in results])
        ros = np.array([r[1] for r in results])
        nus = np.array([r[2] for r in results])
        return als, ros, nus


# ── Quick self-test ───────────────────────────────────────────────────────────
if __name__ == '__main__':
    import os, pathlib
    csv = pathlib.Path(__file__).parent / 'sabr_cube.csv'
    cube = SabrCube(str(csv))

    print("EURUSD 2018-01-03 interpolation:")
    print(f"{'T days':>8} {'alpha':>8} {'rho':>8} {'nu':>8} {'σ_ATM':>8}")
    for td in [5, 10, 21, 42, 63, 84, 126, 168]:
        T = td / 252
        al, ro, nu = cube.interp(20180103, 'EURUSD', T)
        s = sabr_atm_vol(al, ro, nu, T)
        print(f"{td:>8} {al:>8.5f} {ro:>8.5f} {nu:>8.5f} {s:>8.5f}")

    # Check no-arb: total variance monotone
    Ts  = [5,10,21,42,63,84,126,168]
    TVs = []
    for td in Ts:
        T = td/252
        al, ro, nu = cube.interp(20180103, 'EURUSD', T)
        s = sabr_atm_vol(al, ro, nu, T)
        TVs.append(s**2 * T)
    assert all(TVs[i] <= TVs[i+1] for i in range(len(TVs)-1)), "Calendar arbitrage!"
    print("\n✓ No calendar arbitrage (total variance monotone)")
