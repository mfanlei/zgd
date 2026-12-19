#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wb_phase_avg_final_2026-12-19.py — 由三套已完成日志组装 C(s,theta) 表并做圆轨道相位平均
输出：wb_phase_avg_final_2026-12-19.log
"""
import re, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np
from scipy.interpolate import CubicSpline

C2 = 2.99792458e8**2
RP = 4.4e26
A0 = C2 / RP
E_ENV = 2.325857e-10
FAC = A0 / E_ENV

def parse_files(files):
    rows = {}  # s -> {theta: C}
    pat = re.compile(r'L(\d+)_.*?s([0-9.]+)_th([0-9.]+).*?C=([0-9.]+)')
    for fn in files:
        try:
            lines = open(fn).read().splitlines()
        except FileNotFoundError:
            continue
        for ln in lines:
            m = re.search(r's=([0-9.]+)\s+th=\s*([0-9.]+).*?C=([0-9.]+)', ln)
            if not m:
                m = re.search(r'_s([0-9.]+)_th([0-9.]+).*?C=([0-9.]+)', ln)
            if m:
                s = round(float(m.group(1)), 3)
                th = round(float(m.group(2)), 3)
                C = float(m.group(3))
                rows.setdefault(s, {})[th] = C
    return rows

def add_endpoints(rows, s, c0, c90):
    rows.setdefault(s, {})[0.0] = c0
    rows[s][90.0] = c90

# L6 tables
rows = parse_files([os.path.join(HERE,'wb_theta_L6_N241_s010_2026-12-19.log')])
# L8 endpoints + extra
add_endpoints(rows, 2.0, 0.80677, 0.70878)
extra = parse_files([os.path.join(HERE,'wb_theta_L8_N321_s010_s2_extra_2026-12-19.log')])
rows.setdefault(2.0, {}).update(extra.get(2.0, {}))
# L12 tables
l12 = parse_files([os.path.join(HERE,'wb_theta_L12_N161_s030_2026-12-19.log')])
for s, d in l12.items():
    rows.setdefault(s, {}).update(d)

out = []
out.append("=== 直解响应表 C(s/lambda, theta) ===")
order = sorted(rows)
thetas = [0, 15, 30, 45, 60, 75, 90]
for s in order:
    vals = [rows[s].get(float(th)) for th in thetas]
    out.append(f"s={s:.1f}lam: " + " ".join(f"{th}:{v:.5f}" if v is not None else f"{th}:NA" for th, v in zip(thetas, vals)))

# phase average
out.append("\n=== 圆轨道相位平均（cos theta = sin beta cos phi）与直解 gamma ===")
out.append(f"a0={A0:.6e} E={E_ENV:.6e} a0/E={FAC:.5f}")
phi = np.linspace(0, 2*np.pi, 40001)
results = {}
for s in order:
    thetas_rad = np.deg2rad(thetas)
    Cvals = np.array([rows[s].get(float(th)) for th in thetas], dtype=float)
    if np.any(np.isnan(Cvals)):
        out.append(f"s={s}: incomplete, skip")
        continue
    u = np.cos(thetas_rad)**2
    cs = CubicSpline(u[::-1], Cvals[::-1])
    out.append(f"--- s={s:.1f} lam ---")
    results[s] = {}
    for beta in (0, 15, 30, 45, 60, 75, 90):
        cth = np.sin(np.deg2rad(beta)) * np.cos(phi)
        uu = np.clip(cth**2, 0.0, 1.0)
        vals = cs(uu)
        cbar = np.trapezoid(vals, phi) / (2*np.pi)
        gamma = 1.0 + FAC * cbar
        results[s][beta] = cbar
        out.append(f"beta={beta:2d}  Cbar={cbar:.5f}  gamma={gamma:.5f}")
    lo = 1 + FAC * min(results[s].values())
    hi = 1 + FAC * max(results[s].values())
    out.append(f"range beta=0..90: gamma {lo:.5f} .. {hi:.5f}")

text = "\n".join(out)
open(os.path.join(HERE,'wb_phase_avg_final_2026-12-19.log'), 'w').write(text + "\n")
print(text)