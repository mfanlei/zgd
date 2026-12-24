#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Canonical reproduction of the numerical values in Appendix O.

Outputs the three-level omega_c benchmark, omega_b, the CAMB visibility
quantiles, the median/mean-centred half-widths and the full widths for
T_CMB, A_sh and V_sh, and the rough 5%/10%/15% reference.

Run from any directory:
    python reproduce_appendixO.py
"""
from __future__ import annotations

import json
import math

import numpy as np
import camb

from cmb_paths import RESULTS_DIR, ensure_results_dir

C_LIGHT = 299792458.0
G_NEWTON = 6.67430e-11
MPC = 3.0856775814913673e22
H100 = 100.0 * 1000.0 / MPC
RP = 4.4e26

T_NOW = 2.7255
K_B = 1.380649e-23
HBAR = 1.054571817e-34
M_PROTON = 1.67262192369e-27
ZETA3 = 1.2020569031595942
ETA_B = 6.09e-10


def omega_c_from_amplitude(amp: float) -> float:
    return (8.0 * math.pi / 9.0) * (C_LIGHT / (H100 * RP)) ** 2 * amp ** 2


def main() -> None:
    a0_bare = C_LIGHT ** 2 / RP
    omega_c_bare = omega_c_from_amplitude(1.0)

    delta_lin = 0.0106
    Z_early = 1.0 - delta_lin
    omega_c_floor = omega_c_from_amplitude(Z_early)

    delta_wrinkle = 0.0027
    delta_eff = delta_lin + delta_wrinkle
    Z_eff = 1.0 - delta_eff
    omega_c_est = omega_c_from_amplitude(Z_eff)

    # omega_b from the baryon-to-photon ratio of Paper III.
    n_gamma = (2.0 * ZETA3 / math.pi ** 2) * (K_B * T_NOW / (HBAR * C_LIGHT)) ** 3
    rho_b = ETA_B * n_gamma * M_PROTON
    rho_crit_h2 = 3.0 * H100 ** 2 / (8.0 * math.pi * G_NEWTON)
    omega_b = rho_b / rho_crit_h2

    # CAMB visibility and shell projection (Appendix O baseline).
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=67.4, ombh2=0.02237, omch2=0.1200,
                       tau=0.054, mnu=0.06, num_massive_neutrinos=1,
                       nnu=3.046, omk=0)
    res = camb.get_results(pars)
    z = np.linspace(600.0, 1600.0, 20001)
    vis = res.get_background_redshift_evolution(
        z, vars=["visibility"], format="dict"
    )["visibility"]
    eta = res.conformal_time(z)
    w = vis * np.abs(np.gradient(eta, z))
    w /= np.trapezoid(w, z)

    zpk = float(z[np.argmax(w)])
    zmean = float(np.trapezoid(z * w, z))
    zstd = float(math.sqrt(np.trapezoid((z - zmean) ** 2 * w, z)))
    skew = float(np.trapezoid(((z - zmean) / zstd) ** 3 * w, z))
    idx = np.where(w >= w.max() / 2.0)[0]
    fwhm = float(z[idx[-1]] - z[idx[0]])
    cw = np.cumsum(w) * (z[1] - z[0])
    q16, q50, q84 = [float(z[np.searchsorted(cw, p)]) for p in (0.16, 0.50, 0.84)]

    Rp_mpc = RP / MPC
    chi = res.comoving_radial_distance(z)
    f = 1.0 - (chi / Rp_mpc) ** 2
    if np.any(f <= 0.0):
        raise RuntimeError("shell reaches f <= 0 in the integration range")
    S = np.sqrt(f)

    def moments(arr: np.ndarray) -> dict:
        mean = float(np.trapezoid(arr * w, z))
        std = float(math.sqrt(np.trapezoid((arr - mean) ** 2 * w, z)))
        order = np.argsort(arr)
        cw_arr = np.cumsum(w[order])
        cw_arr /= cw_arr[-1]
        qs = [float(arr[order][np.searchsorted(cw_arr, p)]) for p in (0.16, 0.50, 0.84)]
        return dict(mean=mean, std=std, q16=qs[0], q50=qs[1], q84=qs[2])

    quantities = {}
    for name, exponent in (("T_CMB", 1), ("A_sh", 2), ("V_sh", 3)):
        arr = S ** (-exponent)
        m = moments(arr)
        quantities[name] = {
            **m,
            "half_median_lo_pct": (m["q16"] / m["q50"] - 1.0) * 100.0,
            "half_median_hi_pct": (m["q84"] / m["q50"] - 1.0) * 100.0,
            "half_mean_lo_pct": (m["q16"] / m["mean"] - 1.0) * 100.0,
            "half_mean_hi_pct": (m["q84"] / m["mean"] - 1.0) * 100.0,
            "full_pct": (m["q84"] / m["q16"] - 1.0) * 100.0,
        }

    # Rough 5%/10%/15% layer-spread reference.
    eps = 55.0 / 1090.9
    rough = {
        "epsilon": eps,
        "T_pct": (1.0 - (1.0 - eps)) * 100.0,
        "A_pct": (1.0 - (1.0 - eps) ** 2) * 100.0,
        "V_pct": (1.0 - (1.0 - eps) ** 3) * 100.0,
    }

    comparison = {}
    for name, value in (("bare", omega_c_bare),
                        ("floor", omega_c_floor),
                        ("estimate", omega_c_est)):
        comparison[name] = {
            "vs_Planck_0.1200_pct": (value / 0.1200 - 1.0) * 100.0,
            "vs_DPL_0.1195_pct": (value / 0.1195 - 1.0) * 100.0,
        }

    out = {
        "a0_bare_m_s2": a0_bare,
        "a0_floor_m_s2": Z_early * a0_bare,
        "a0_estimate_m_s2": Z_eff * a0_bare,
        "omega_c_bare": omega_c_bare,
        "omega_c_floor": omega_c_floor,
        "omega_c_estimate": omega_c_est,
        "Z_early": Z_early,
        "Z_eff": Z_eff,
        "delta_eff": delta_eff,
        "omega_b": omega_b,
        "n_gamma_m3": n_gamma,
        "comparison": comparison,
        "visibility": {
            "z_peak": zpk, "z_mean": zmean, "z_std": zstd,
            "skew": skew, "fwhm": fwhm, "q16": q16, "q50": q50, "q84": q84,
        },
        "shell": quantities,
        "rough_reference": rough,
    }

    print("Appendix O canonical reproduction")
    print(f"a0 bare = {a0_bare:.6e} m/s^2")
    print(f"omega_c bare = {omega_c_bare:.6f}")
    print(f"omega_c floor (1.06%) = {omega_c_floor:.6f}")
    print(f"omega_c estimate (1.33%) = {omega_c_est:.6f}")
    print(f"omega_b = {omega_b:.6f}")
    print(f"visibility: z_peak={zpk:.1f}, mean={zmean:.1f}, std={zstd:.1f}, "
          f"skew={skew:.3f}, FWHM={fwhm:.1f}")
    print(f"Q16/Q50/Q84 = {q16:.1f}/{q50:.1f}/{q84:.1f}")
    for name, d in quantities.items():
        print(f"{name}: median half = {d['half_median_lo_pct']:+.2f}/{d['half_median_hi_pct']:+.2f}%, "
              f"mean half = {d['half_mean_lo_pct']:+.2f}/{d['half_mean_hi_pct']:+.2f}%, "
              f"full = {d['full_pct']:+.2f}%")
    print(f"rough 5/10/15 reference: {rough['T_pct']:.2f}/{rough['A_pct']:.2f}/{rough['V_pct']:.2f}%")

    fn = ensure_results_dir() / "appendixO_reproduction.json"
    with open(fn, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)
    print("written", fn)


if __name__ == "__main__":
    main()