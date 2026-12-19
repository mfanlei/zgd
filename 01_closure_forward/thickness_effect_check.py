#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thickness_effect_check.py — 薄盘 vs sech² 厚盘的解析/数值核对
==============================================================
(a) 指数盘在 sech² 垂向分布下，赤道面旋转速度 V(R) 相对薄盘的比值。
    垂直 Fourier/Laplace 因子必须取
        P(a) = ∫_0^∞ sech²(t) e^{-a t} dt,
    而不是 Fourier 变换 πa/sinh(πa/2)（两者不同，旧版曾因用错因子作废）。
(b) 传播到 x、g 与表观 a0 的完整链路见 forward_ngc6503_twopi.py 的“厚度修正”
    段（NGC 6503 实例），本脚本只核对纯盘速度比。

用法：python thickness_effect_check.py
输出：同时写入 thickness_effect_check.log
"""
import os
import numpy as np
from scipy.special import j1

HERE = os.path.dirname(os.path.abspath(__file__))

# Gauss-Legendre on [0, 30] for P(a)=∫_0^∞ sech²t e^{-a t} dt
_T, _W = np.polynomial.legendre.leggauss(200)
_T = (_T + 1.0) * 15.0
_W = _W * 15.0
_S2 = 1.0 / np.cosh(_T) ** 2


def P_sech2(a):
    a = np.atleast_1d(np.asarray(a, float))
    return np.array([np.sum(_W * _S2 * np.exp(-aa * _T)) for aa in a])


def ratio(R, Rd, z0, nk=20000):
    u = np.linspace(1e-5, 60.0, nk)
    base = u * j1(u * R / Rd) * (1.0 + u * u) ** (-1.5)
    F = P_sech2(u * (z0 / Rd))
    return np.trapezoid(base * F, u) / np.trapezoid(base, u)


def main():
    out = []
    def P(s=""):
        out.append(s)
        print(s)

    P("=== 指数盘：sech² 厚盘相对薄盘的旋转速度 V(R) 比 ===")
    P("%8s %12s %12s %12s" % ("R/Rd", "z0/Rd=.10", ".15", ".20"))
    for R in (1.0, 2.0, 3.0, 4.0, 5.0):
        vals = []
        for z in (0.10, 0.15, 0.20):
            r = ratio(R, 1.0, z)
            vals.append(np.sqrt(max(r, 0.0)))
        P("%8.1f %12.4f %12.4f %12.4f" % (R, *vals))
    P()
    P("变化百分比 dV/V（相对薄盘）：")
    for z in (0.10, 0.15, 0.20):
        P("  z0/Rd=%.2f: " % z + " ".join("%.2f%%" % ((np.sqrt(ratio(R, 1.0, z)) - 1.0) * 100)
                                          for R in (1.0, 2.0, 3.0)))
    P()
    P("注：完整的 x -> g -> 表观 a0 传播（NGC 6503）见 forward_ngc6503_twopi.py。")
    open(os.path.join(HERE, "thickness_effect_check.log"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()