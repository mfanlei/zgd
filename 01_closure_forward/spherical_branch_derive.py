#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
spherical_branch_derive.py — 新图景在（近）球对称下的推导与数值检验
================================================================
解析部分：
 (1) p=3 球对称通量律  r²|g|g = G a0 M(<r)  ⇒ |g|=√(G a0 M(<r))/r  （精确、无自由常数）
 (2) 壳层定理：外部球壳对内部场零贡献 ⇒ 球对称下不存在“环境稀释” ⇒ g≡1
 (3) 各向异性微扰：g(θ)=g0(1+εP2)，通量约束给 g0=g_sph(1+ε²/5)^{-1/2}≈g_sph(1−ε²/10)
     ⇒ 偏离球对称的压低是二阶小量

数值部分（轴对称有限体积 p=3 求解器 kappa_solver2）：
 A. 高斯椭球 c/a=0.3,0.5,1.0,1.2,1.5,2.0：中平面（赤道）与极轴场相对球对称的比；
    表 tab:ellipsoid 使用相对 c/a=1 基准的比值以消去网格系统差。
 B. 外部球壳检验：球 + 外壳，内部场是否不变。

用法：python spherical_branch_derive.py
输出：同时写入 spherical_branch_derive.log
"""
import os
import time
import numpy as np
import kappa_solver2 as ks

HERE = os.path.dirname(os.path.abspath(__file__))
CA_LIST = [0.3, 0.5, 1.0, 1.2, 1.5, 2.0]
S_PROBE = [3.0, 4.0, 5.0]


def make_ellip(g, ca=1.0, s_s=1.0):
    """轴对称椭球高斯：赤道尺度 s_s，极轴尺度 ca*s_s。"""
    rho = np.exp(-(g.RR**2 + (g.zz / ca)**2) / (2 * s_s**2))
    rho *= 0.5 / np.sum(rho * 2 * np.pi * g.RR * g.h * g.h)
    return rho


def make_sphere_plus_shell(g, s_s=1.0, s_shell=6.0, w_shell=0.6, frac=0.3):
    """中心球 + 外部球壳；壳占总质量 frac。"""
    r = np.sqrt(g.RR**2 + g.zz**2)
    core = np.exp(-r**2 / (2 * s_s**2))
    shell = np.exp(-(r - s_shell)**2 / (2 * w_shell**2))
    shell *= (frac / (1 - frac)) * np.sum(core * 2 * np.pi * g.RR * g.h * g.h) \
             / np.sum(shell * 2 * np.pi * g.RR * g.h * g.h)
    rho = core + shell
    rho *= 0.5 / np.sum(rho * 2 * np.pi * g.RR * g.h * g.h)
    return rho


def ratios(g, U, rho, s):
    """返回赤道/极轴 g_eff（相对同半径球对称通量值）与球内质量。"""
    i = int(round(s / g.h - 0.5))
    i = min(max(i, 1), g.N - 2)
    P = U.reshape(g.N, g.N)
    dR = (P[i + 1, 0] - P[i - 1, 0]) / (2 * g.h)
    dz = (P[0, i + 1] - P[0, i - 1]) / (2 * g.h)
    Mt = ks.Menc_tilde(g, rho, s)
    ref = np.sqrt(max(Mt, 1e-30)) / s
    return abs(dR) / ref, abs(dz) / ref, Mt


def main():
    out = []
    def P(s=""):
        out.append(s)
        print(s)

    N, h = 120, 0.12
    P("=" * 92)
    P("A. 椭球（赤道尺度=1，极轴/赤道=c/a）：场相对球对称通量值 √(GM(<r))/r 的比")
    P("   表 tab:ellipsoid 采用相对 c/a=1 基准的比值（消网格系统差）")
    P("%6s %8s %10s %10s %10s %8s" % ("c/a", "probe s", "赤道 raw", "极轴 raw", "M(<s)", "conv"))
    results = {}
    for ca in CA_LIST:
        g = ks.Grid(N, h, 1.0)
        rho = make_ellip(g, ca)
        t0 = time.time()
        U, info = ks.solve(g, rho, verbose=False)
        results[ca] = {}
        for s in S_PROBE:
            eq, po, Mt = ratios(g, U, rho, s)
            results[ca][s] = (eq, po, Mt)
            P("%6.2f %8.1f %10.4f %10.4f %10.4f %8s"
              % (ca, s, eq, po, Mt, info.get("converged", "?")))
        P("  c/a=%.2f 用时 %.1fs" % (ca, time.time() - t0))

    base = results[1.0]
    P()
    P("B. 归一化到 c/a=1 基准（正文表 tab:ellipsoid）")
    P("%6s %24s %24s" % ("c/a", "赤道 g（s=3/4/5）", "极轴 g"))
    for ca in CA_LIST:
        eqs = [results[ca][s][0] / base[s][0] for s in S_PROBE]
        pos = [results[ca][s][1] / base[s][1] for s in S_PROBE]
        P("%6.2f %24s %24s"
          % (ca, " / ".join("%.3f" % v for v in eqs),
             " / ".join("%.3f" % v for v in pos)))
    P()
    P("球对称自检（c/a=1）：s=3/4/5 raw 赤道 = %s；极轴 = %s"
      % (" / ".join("%.4f" % base[s][0] for s in S_PROBE),
         " / ".join("%.4f" % base[s][1] for s in S_PROBE)))
    P()
    P("=" * 92)
    P("C. 壳层定理检验：中心球 vs 中心球+外部球壳（外壳在 s=6，占质量 30%）")
    for tag, mk in [("仅中心球", lambda g: make_ellip(g, 1.0)),
                    ("球+外壳", lambda g: make_sphere_plus_shell(g))]:
        g = ks.Grid(N, h, 1.0)
        rho = mk(g)
        U, info = ks.solve(g, rho, verbose=False)
        out_str = []
        for s in [2.0, 3.0]:
            eq, po, Mt = ratios(g, U, rho, s)
            out_str.append("s=%.0f: g/g_sph=%.4f M(<s)=%.4f" % (s, eq, Mt))
        P("  %-8s " % tag + "  ".join(out_str) + "  conv=%s" % info.get("converged"))
    P("=" * 92)
    open(os.path.join(HERE, "spherical_branch_derive.log"), "w", encoding="utf-8").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()