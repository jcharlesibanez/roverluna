"""Ground temperature: equilibrium in sunlight, and a 1D heat model of the regolith.

Regolith properties follow Hayne et al. (2017), J. Geophys. Res. Planets 122.
"""

import numpy as np

SIGMA = 5.670374e-8
ALBEDO, EMISSIVITY = 0.12, 0.95
LUNAR_DAY = 29.530589 * 86400.0
HEAT_FLOW = 0.018  # W/m^2 from the interior
CAVE_TEMP = 250.0  # K, deep in a tube, away from skylights


def equilibrium_temp(flux, floor=95.0):
    """Surface temperature (K) of ground absorbing `flux` W/m^2, never below `floor`."""
    return ((1 - ALBEDO) * np.asarray(flux) / (EMISSIVITY * SIGMA) + floor**4) ** 0.25


def diurnal(flux_of_time, days=12, steps=2400, layers=20):
    """Surface temperature over the last lunar day for a given flux(time in seconds)."""
    H, rho_s, rho_d, ks, kd, chi = 0.06, 1100.0, 1800.0, 7.4e-4, 3.4e-3, 2.7
    dz = 0.0025 * 1.22 ** np.arange(layers)
    z = np.cumsum(dz) - dz / 2
    rho = rho_d - (rho_d - rho_s) * np.exp(-z / H)
    kc = kd - (kd - ks) * (rho_d - rho) / (rho_d - rho_s)
    T = np.full(layers, 230.0)
    dt = LUNAR_DAY / steps
    gap = (dz[1:] + dz[:-1]) / 2
    out = np.zeros(steps)
    from scipy.linalg import solve_banded

    Ts = 230.0
    for i in range(days * steps):
        t = i * dt
        k = kc * (1 + chi * (T / 350.0) ** 3)
        ki = (k[1:] + k[:-1]) / 2
        cp = np.maximum(-3.6125 + 2.7431 * T + 2.3616e-3 * T**2 - 1.2340e-5 * T**3 + 8.9093e-9 * T**4, 50.0)
        # Newton solve for the radiating skin temperature above the first layer.
        g, q = k[0] / (dz[0] / 2), (1 - ALBEDO) * max(flux_of_time(t), 0.0)
        for _ in range(12):
            fn = q + g * (T[0] - Ts) - EMISSIVITY * SIGMA * Ts**4
            Ts = max(Ts + fn / (g + 4 * EMISSIVITY * SIGMA * Ts**3), 20.0)
        a = dt / (rho * cp * dz)
        up, dn = np.r_[g, ki / gap], np.r_[ki / gap, 0.0]
        ab = np.zeros((3, layers))
        ab[1] = 1 + a * (up + dn)
        ab[0, 1:] = -a[:-1] * dn[:-1]
        ab[2, :-1] = -a[1:] * up[1:]
        rhs = T.copy()
        rhs[0] += a[0] * g * Ts
        rhs[-1] += a[-1] * HEAT_FLOW
        T = solve_banded((1, 1), ab, rhs)
        if i >= (days - 1) * steps:
            out[i - (days - 1) * steps] = Ts
    return out
