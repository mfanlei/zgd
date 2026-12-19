#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""w0_n_sensitivity.py — 物理基准主闭合下 w0、n 对 g 与典型表观标度的敏感度。"""
import numpy as np
from scipy.optimize import least_squares

# 物理基准：Z0=64.84/70.85，a0_bg=Z0 c^2/Rp
Z0 = 64.84 / 70.85
CL = 2.99792458e8
RP = 4.4e26
A0 = Z0 * CL**2 / RP
SQ = np.sqrt(Z0)

SB = 2 / np.pi
W0 = 1.88984227
N = 1.95016037

# 物理基准九箱（与 physical_sparc_tables_2026-12-19.py 同源）
BX = np.array([.0085, .0133, .0205, .0314, .0486, .0796, .1425, .2794, .6036]) / Z0
BF = np.array([.731, .534, .582, .601, .618, .608, .607, .513, .471]) / SQ


def gcl(x, sb=SB, w0=W0, n=N):
    x = np.asarray(x, float)
    g = np.full_like(x, 0.5)
    sq = np.sqrt(np.maximum(x, 0.0))
    for _ in range(1000):
        w = x + g * sq
        gn = sb / (1 + (w / w0) ** n)
        if np.max(np.abs(gn - g)) < 1e-14:
            return gn
        g = 0.5 * (g + gn)
    return g


def fitN(n):
    r = least_squares(
        lambda p: [gcl(xx, p[0], p[1], n) - yy for xx, yy in zip(BX, BF)],
        [.63, 2.2], bounds=([.05, .05], [1.5, 50]), max_nfev=5000)
    return r.x, float(np.sqrt(np.mean(r.fun ** 2)))


print("w0 扫描（固定 n=%.5f, s_b=2/pi, 物理基准 x）" % N)
for x in [0.0093, 0.0378, 0.1694, 0.60]:
    g0 = float(gcl(x))
    gm = float(gcl(x, w0=W0 * 0.8))
    gp = float(gcl(x, w0=W0 * 1.2))
    print(f"x={x:.4f}: g={g0:.4f}; w0*0.8 -> {gm:.4f} ({(gm/g0-1)*100:+.2f}%); "
          f"w0*1.2 -> {gp:.4f} ({(gp/g0-1)*100:+.2f}%); "
          f"a0eff 比 {((gm/g0)**2-1)*100:+.2f}% / {((gp/g0)**2-1)*100:+.2f}%")

print("\nn 浮动族（每个 n 重新拟合 s_b, w0），x=0.0378 处 (q+g)^2 a0_bg（q=%.4f）" % np.sqrt(0.0378))
q = np.sqrt(0.0378)
vals = []
for n in [0.3, 0.5, 0.7, 1.0, 1.241, 1.5, 2.0, 3.0]:
    p, rms = fitN(n)
    g = float(gcl(0.0378, p[0], p[1], n))
    ae = (q + g) ** 2 * A0
    vals.append((n, p[0], p[1], rms, g, ae))
    print(f"n={n:.3f}: sb={p[0]:.6f} w0={p[1]:.4f} rms={rms:.6f} "
          f"g={g:.4f} (q+g)^2 a0_bg={ae:.4e}")
print("n=0.3--3 范围内 (q+g)^2 a0_bg 极值: %.4e -- %.4e (相对变化 %.2f%%)" %
      (min(v[5] for v in vals), max(v[5] for v in vals),
       100 * (max(v[5] for v in vals) / min(v[5] for v in vals) - 1)))
print("n=1.0--1.5 范围内 (q+g)^2 a0_bg 极值: %.4e -- %.4e" %
      (min(v[5] for v in vals if 1.0 <= v[0] <= 1.5),
       max(v[5] for v in vals if 1.0 <= v[0] <= 1.5)))