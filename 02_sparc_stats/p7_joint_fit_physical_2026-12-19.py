#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p7_joint_fit_physical_2026-12-19.py
15 箱联合拟合的物理基准版：固定 s_b=2/pi，闭合 g=F(w)；
高 x 端沿用九箱样本定义，在物理基准 x 上按 0.2 dex 从 x=1 延伸到 log10 x≈1.2。
尾部截断基准 p=1.217（由太阳系层级约束得到）。
用法：python p7_joint_fit_physical_2026-12-19.py
"""
import os
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'MassModels_Lelli2016c.mrt.txt')
Z0 = 64.84 / 70.85
SQ = np.sqrt(Z0)
A0 = 2.042625406e-10 * Z0       # 物理基准 a0_bg
KPC = 3.085677581e19
KMS = 1.0e3
ML_D, ML_B = 0.5, 0.7
SB = 2.0 / np.pi
PTAIL = 1.217
BAD6 = {'F563-1', 'F583-1', 'UGC00731', 'UGC04278', 'UGC05829', 'UGC12732'}

# 论文原九箱的物理基准值（旧裸基准分箱按 x/Z0、F/sqrt(Z0) 换算的印刷值）
BX9 = np.array([0.0085, 0.0133, 0.0205, 0.0314, 0.0486,
                0.0796, 0.1425, 0.2794, 0.6036]) / Z0
BF9 = np.array([0.731, 0.534, 0.582, 0.601, 0.618,
                0.608, 0.607, 0.513, 0.471]) / SQ
EDGES = np.array([-2.2, -2.0, -1.8, -1.6, -1.4, -1.2, -1.0, -0.7, -0.4,
                  0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2])


def load_sample(use_bad6=True, use_cuts=True):
    rows = []
    for ln in open(DATA, encoding='utf-8', errors='ignore'):
        if len(ln) < 60 or not ln[12:18].strip():
            continue
        try:
            R = float(ln[19:25]); Vo = float(ln[26:32])
            Vg = float(ln[39:45]); Vd = float(ln[46:52]); Vb = float(ln[53:59])
        except ValueError:
            continue
        rows.append((ln[0:11].strip(), R, Vo, Vg, Vd, Vb))
    XX, FF, ID = [], [], []
    for gi in sorted(set(r[0] for r in rows)):
        if use_bad6 and gi in BAD6:
            continue
        sub = sorted([r for r in rows if r[0] == gi], key=lambda r: r[1])
        R = np.array([r[1] for r in sub]); Vo = np.array([r[2] for r in sub])
        Vg = np.array([r[3] for r in sub]); Vd = np.array([r[4] for r in sub])
        Vb = np.array([r[5] for r in sub])
        Vbar2 = Vg**2 + ML_D * Vd**2 + ML_B * Vb**2
        go = (Vo * KMS)**2 / (R * KPC)
        gb = (Vbar2 * KMS**2) / (R * KPC)
        ok = (go > 0) & (gb > 0)
        if use_cuts:
            ok &= (Vo > 5.0) & (R > 0.3)
            if ok.sum() < 3:
                continue
        x = gb[ok] / A0
        F = (go[ok] / gb[ok] - 1.0) * np.sqrt(x)
        XX.extend(x); FF.extend(F); ID.extend([gi] * int(ok.sum()))
    return np.array(XX), np.array(FF), np.array(ID)


def make_bins(x, F):
    lx = np.log10(x)
    X, G, N, E = [], [], [], []
    for i in range(len(EDGES) - 1):
        m = (lx >= EDGES[i]) & (lx < EDGES[i + 1])
        if m.sum() < 20:
            continue
        X.append(np.median(x[m])); G.append(np.median(F[m])); N.append(int(m.sum()))
        E.append((EDGES[i], EDGES[i + 1]))
    return np.array(X), np.array(G), np.array(N), E


def g_closure(x, sb, w0, n):
    x = np.asarray(x, float)
    g = np.full_like(x, 0.5)
    sq = np.sqrt(x)
    for _ in range(800):
        w = x + g * sq
        g = 0.5 * (g + sb / (1.0 + (w / w0) ** n))
    return g


def f_trunc(x, p=1.0):
    x = np.asarray(x, float)
    f = np.ones_like(x)
    s = (x > 0.2) & (x <= 1.0)
    f[s] = 10 ** np.interp(np.log10(x[s]), np.log10([0.2, 1.0]), np.log10([1.0, 0.5]))
    s = (x > 1.0) & (x <= 5.0)
    f[s] = 10 ** np.interp(np.log10(x[s]), np.log10([1.0, 5.0]), np.log10([0.5, 0.1]))
    s = x > 5.0
    f[s] = 0.1 * (x[s] / 5.0) ** (-p)
    return f


def f_tail(x, xt, p):
    x = np.asarray(x, float)
    f = np.ones_like(x)
    s = x > xt
    f[s] = (xt / x[s]) ** p
    return f


def fit(name, fun, p0, bounds, X, G):
    r = least_squares(fun, p0, bounds=bounds, max_nfev=10000)
    res = r.fun
    n = len(X); k = len(r.x); sse = float(np.sum(res ** 2))
    rms = float(np.sqrt(np.mean(res ** 2)))
    aic = n * np.log(sse / n) + 2 * k
    bic = n * np.log(sse / n) + k * np.log(n)
    print(f"{name:<24s} p={np.array2string(r.x, precision=4, suppress_small=True):<32s} rms={rms:.5f} AIC={aic:8.2f} BIC={bic:8.2f}")
    return r, rms, aic, bic


def main():
    x9, F9, _ = load_sample(True, True)
    X15, G15, N15, E15 = make_bins(x9, F9)
    X = np.concatenate([BX9, X15[9:]])
    G = np.concatenate([BF9, G15[9:]])
    print(f"Z0={Z0:.10f}  15-box physical fit (N_bins={len(X)})")
    results = {}
    results['C0'] = fit("C0 常数", lambda q: q[0] - G, [.4], ([.05], [1.5]), X, G)
    results['C1'] = fit("C1 常数+f_trunc", lambda q: f_trunc(X, 1.0) * q[0] - G, [.6], ([.05], [1.5]), X, G)
    results['F'] = fit("F 闭合(s_b=2/pi)", lambda q: g_closure(X, SB, q[0], q[1]) - G, [1.9, 1.9], ([.05, .2], [50, 5]), X, G)
    results['CF'] = fit("CF 闭合*f_trunc", lambda q: f_trunc(X, 1.0) * g_closure(X, SB, q[0], q[1]) - G, [1.9, 1.9], ([.05, .2], [50, 5]), X, G)
    results['CFl'] = fit("CFl 闭合*f_trunc^lam", lambda q: f_trunc(X, 1.0) ** q[2] * g_closure(X, SB, q[0], q[1]) - G, [1.9, 1.9, 0.], ([.05, .2, -2], [50, 5, 3]), X, G)
    results['CT'] = fit("CT 闭合*尾截断", lambda q: f_tail(X, np.exp(q[2]), PTAIL) * g_closure(X, SB, q[0], q[1]) - G, [1.9, 1.9, np.log(15)], ([.05, .2, np.log(5)], [50, 5, np.log(1e5)]), X, G)
    rmsF = results['F'][1]
    print("\nJ1: F rms vs 9-bin 0.053304, diff %+.5f" % (rmsF - 0.053304))
    print("J2: CF-F dRMS %+.5f, dAIC %+.2f" % (results['CF'][1] - rmsF, results['CF'][2] - results['F'][2]))
    print("J3: lambda %.4f dRMS %+.5f dAIC %+.2f" % (results['CFl'][0].x[2], results['CFl'][1] - rmsF, results['CFl'][2] - results['F'][2]))
    print("\nxt scan (p=%.3f):" % PTAIL)
    for xt in (5, 10, 15, 20):
        r = least_squares(lambda q: f_tail(X, xt, PTAIL) * g_closure(X, SB, q[0], q[1]) - G, [1.9, 1.9],
                          bounds=([.05, .2], [50, 5]), max_nfev=8000)
        print(" xt=%4.1f w0=%.4f n=%.4f rms=%.5f drms=%+.5f" % (xt, r.x[0], r.x[1], np.sqrt(np.mean(r.fun ** 2)), np.sqrt(np.mean(r.fun ** 2)) - rmsF))


if __name__ == '__main__':
    main()
