#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Shared model utilities for corrected cluster-core lensing calculations.
Model (same as original bcgicm scripts):
  BCG: Hernquist, M(<r)=M_BCG*r^2/(r+a)^2, a=20 kpc
  ICM: beta model, rho=rho0*(1+(r/rc)^2)^(-3*beta/2), rc=150 kpc, beta=0.6
  Total baryonic mass fixed at 5e12 Msun; outer cutoff R_MAX=3000 kpc (beta=0.6 needs it).
Newtonian deflection is computed by the spherical line-of-sight integral
  alpha_N = (2 G b / c^2) ∫ M(<r)/r^3 dz = 4 G M_2D(<b)/(c^2 b),
not the point-mass proxy 4 G M_3D(<b)/(c^2 b).
"""
import warnings
import numpy as np
from scipy.integrate import quad, IntegrationWarning
from scipy.interpolate import PchipInterpolator

warnings.filterwarnings("ignore", category=IntegrationWarning)

G = 6.67430e-11
c = 2.99792458e8
Msun = 1.98892e30
kpc = 3.085677581e19
RP = 4.4e26
A0 = (64.84/70.85) * c * c / RP  # 共享时间—视界通道的物理基准 Z0*a0
M_TOT_BAR = 5.0e12
B_IMPACT = 100.0
R_MAX = 3000.0
A_BCG = 20.0
R_C = 150.0
BETA = 0.6
Z_MAX = np.sqrt(R_MAX**2 - B_IMPACT**2)


def build_mass_interp(M_bcg, r_max=R_MAX):
    """Return Pchip interpolator of M_bcg+M_icm(<r) in Msun for r in kpc."""
    M_icm = M_TOT_BAR - M_bcg
    rg = np.logspace(np.log10(0.1), np.log10(r_max), 500)
    x = rg / A_BCG
    M_bcg_arr = M_bcg * (x / (1.0 + x)) ** 2

    def integrand(xx):
        return xx * xx * (1.0 + xx * xx) ** (-1.5 * BETA)

    total = quad(integrand, 0.0, r_max / R_C, limit=300)[0]
    M_icm_arr = np.array([quad(integrand, 0.0, min(xx, r_max / R_C), limit=100)[0]
                          for xx in rg / R_C]) * M_icm / total
    return PchipInterpolator(rg, M_bcg_arr + M_icm_arr)


def alpha_geo(b=B_IMPACT, m_interp=None):
    """Geometric deflection: (2b/c^2) ∫ sqrt(G M(<r) a0)/r^2 dz (SI)."""
    if m_interp is None:
        m_interp = build_mass_interp(M_TOT_BAR / 2.0)
    def integrand(z):
        r = min(np.sqrt(b * b + z * z), R_MAX)
        return np.sqrt(G * m_interp(r) * Msun * A0) / (b * b + z * z)
    val, _ = quad(integrand, -Z_MAX, Z_MAX, limit=300, epsrel=1e-10)
    return 2.0 * b * kpc / c**2 * (val / kpc)


def alpha_n_true(b=B_IMPACT, m_interp=None):
    """Newtonian deflection of extended spherical mass via LOS integral (SI)."""
    if m_interp is None:
        m_interp = build_mass_interp(M_TOT_BAR / 2.0)
    def integrand(z):
        r = min(np.sqrt(b * b + z * z), R_MAX)
        return m_interp(r) * Msun / (b * b + z * z) ** 1.5
    val, _ = quad(integrand, -Z_MAX, Z_MAX, limit=300, epsrel=1e-10)
    return 2.0 * G * b * kpc / c**2 * (val / kpc**2)


def alpha_n_proxy(b=B_IMPACT, m_interp=None):
    """Old point-mass proxy (kept only for comparison/reproduction)."""
    if m_interp is None:
        m_interp = build_mass_interp(M_TOT_BAR / 2.0)
    return 4.0 * G * m_interp(b) * Msun / (c**2 * b * kpc)


def fill_ratio(ratio, f_bar, use_true=True, b=B_IMPACT):
    """alpha_geo / (alpha_obs - alpha_N), total mass = baryon / f_bar."""
    m_interp = build_mass_interp(M_TOT_BAR * ratio / (1.0 + ratio))
    an = alpha_n_true(b, m_interp) if use_true else alpha_n_proxy(b, m_interp)
    ag = alpha_geo(b, m_interp)
    return ag / ((1.0 / f_bar - 1.0) * an)


def residual_percent_of_obs(ratio, f_bar, b=B_IMPACT):
    """(alpha_obs - alpha_N - alpha_geo)/alpha_obs in percent (true N)."""
    return 100.0 * (1.0 - f_bar) * (1.0 - fill_ratio(ratio, f_bar, True, b))


def c_eff(ratio, b=B_IMPACT):
    """Effective C in alpha_geo/alpha_N = (pi C/2) sqrt(a0/g_N(b)); point mass C=1."""
    m_interp = build_mass_interp(M_TOT_BAR * ratio / (1.0 + ratio))
    an = alpha_n_true(b, m_interp)
    ag = alpha_geo(b, m_interp)
    xb = G * m_interp(b) * Msun / ((b * kpc) ** 2 * A0)
    return (ag / an) / ((np.pi / 2.0) * np.sqrt(1.0 / xb))
