#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
核对附录 B（星系团透镜路径积分）的推导与数值口径。
- 几何偏折：严格视线路径积分 alpha_geo = (2b/c^2) ∫ sqrt(G M(<r) a0)/r^2 dz
- 牛顿偏折（正确，延展球对称）：alpha_N = (2bG/c^2) ∫ M(<r)/r^3 dz = 4G M_2D(<b)/(c^2 b)
- 旧脚本 bcgicm*.py 用点质量代理 alpha_N_proxy = 4G M_3D(<b)/(c^2 b)，且视线积分截到 ±10b=±1 Mpc
- 本脚本积分到模型半径 R_max=3000 kpc（z_max=sqrt(R_max^2-b^2)），质量模型与旧脚本一致
"""
import warnings
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)
from scipy.integrate import quad, IntegrationWarning
from scipy.interpolate import PchipInterpolator

warnings.filterwarnings('ignore', category=IntegrationWarning)
G = 6.67430e-11
c = 2.99792458e8
Msun = 1.98892e30
kpc = 3.085677581e19
Rp = 4.4e26
a0 = (64.84/70.85) * c * c / Rp
Mtot = 5e12
b = 100.0
rc = 150.0
beta = 0.6
abc = 20.0
Rmax = 3000.0
zmax = np.sqrt(Rmax**2 - b**2)

def build(Mbcg):
    rg = np.logspace(np.log10(0.1), np.log10(Rmax), 500)
    x = rg / abc
    Mbcg_arr = Mbcg * (x / (1 + x)) ** 2
    fn = lambda x: x * x * (1 + x * x) ** (-1.5 * beta)
    total = quad(fn, 0, Rmax / rc, limit=300)[0]
    Micm_arr = np.array([quad(fn, 0, min(xx, Rmax / rc), limit=100)[0] for xx in rg / rc]) * (Mtot - Mbcg) / total
    return PchipInterpolator(rg, Mbcg_arr + Micm_arr)

def alpha_geo(Mi):
    val, _ = quad(lambda z: np.sqrt(G * Mi(min(np.sqrt(b*b + z*z), Rmax)) * Msun * a0) / (b*b + z*z),
                  -zmax, zmax, limit=300, epsrel=1e-10)
    return 2 * b * kpc / c**2 * (val / kpc)

def alpha_N_true(Mi):
    val, _ = quad(lambda z: Mi(min(np.sqrt(b*b + z*z), Rmax)) * Msun / (b*b + z*z) ** 1.5,
                  -zmax, zmax, limit=300, epsrel=1e-10)
    return 2 * G * b * kpc / c**2 * (val / kpc**2)

def alpha_N_proxy(Mi):
    return 4 * G * Mi(b) * Msun / (c**2 * b * kpc)

print("=== 0) 模型截断与收敛 ===")
print(f" R_max={Rmax:.0f} kpc, z_max={zmax:.1f} kpc (b={b:.0f} kpc)")
MI = build(Mtot / 2)
print(f" ratio=1: alpha_geo={alpha_geo(MI):.6e}, alpha_N_true={alpha_N_true(MI):.6e}, alpha_N_proxy={alpha_N_proxy(MI):.6e}")

print("\n=== 1) 牛顿偏折代理 vs 正确延展值 ===")
print(" ratio  proxy/true  aG/proxy  aG/true  (pi/2)sqrt(1/xb)  C_eff_true")
for r in [0.03, 0.05, 0.1, 0.3, 1.0, 1.39, 1.93, 3.0]:
    MI = build(Mtot * r / (1 + r))
    anp, ant, ag = alpha_N_proxy(MI), alpha_N_true(MI), alpha_geo(MI)
    xb = G * MI(b) * Msun / ((b * kpc) ** 2 * a0)
    pred = (np.pi / 2) * np.sqrt(1 / xb)
    print(f" {r:5.2f} {anp/ant:10.3f} {ag/anp:9.3f} {ag/ant:8.3f} {pred:12.3f} {ag/ant/pred:10.3f}")

print("\n=== 2) 填补率表：proxy gap / true gap（均完整视线积分） ===")
print(" ratio |  fbar=.20 old/new  |  fbar=.10 old/new  |  fbar=.05 old/new")
for r in [0.03, 0.05, 0.10, 1.00, 1.39, 1.93, 3.00]:
    MI = build(Mtot * r / (1 + r))
    anp, ant, ag = alpha_N_proxy(MI), alpha_N_true(MI), alpha_geo(MI)
    out = []
    for fb in [0.20, 0.10, 0.05]:
        out.append((ag / ((1/fb - 1) * anp), ag / ((1/fb - 1) * ant)))
    print(f" {r:5.2f} | {out[0][0]:7.3f} / {out[0][1]:7.3f} | {out[1][0]:7.3f} / {out[1][1]:7.3f} | {out[2][0]:7.3f} / {out[2][1]:7.3f}")

print("\n=== 3) fbar=0.20 的 fill=1 与 ±5% 窗口（新口径） ===")
def fill_new(r, fb=0.20):
    MI = build(Mtot * r / (1 + r))
    return alpha_geo(MI) / ((1 / fb - 1) * alpha_N_true(MI))
rr = np.logspace(np.log10(0.2), np.log10(3.0), 80)
vv = np.array([fill_new(r) for r in rr])
for level in [1.05, 1.00, 0.95]:
    crossings = []
    for i in range(len(rr) - 1):
        if (vv[i] - level) * (vv[i + 1] - level) < 0:
            rt = rr[i] * (rr[i + 1] / rr[i]) ** ((level - vv[i]) / (vv[i + 1] - vv[i]))
            crossings.append(rt)
    print(f" fill={level:.2f} 交点: " + ", ".join(f"{x:.3f}" for x in crossings))

print("\n=== 4) 富团参考点 fbar=.05, ratio=.03 ===")
r = 0.03; MI = build(Mtot * r / (1 + r))
for fb in [0.05, 0.10, 0.20]:
    old = alpha_geo(MI) / ((1 / fb - 1) * alpha_N_proxy(MI))
    new = alpha_geo(MI) / ((1 / fb - 1) * alpha_N_true(MI))
    print(f" fbar={fb:.2f}: old={old:.3f}  new={new:.3f}")
