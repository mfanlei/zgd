#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forward_ngc6503_twopi.py — 典型星系正向建模（NGC 6503）
====================================================
只用「形态 + 质量分布」（SBdisk 测光、SPARC 质量模型的气体列），
不使用 Vobs（仅在最后对照）。

链条：
  3D 质量块（环×垂向层）→ 中面牛顿场 g_N(R) → x=g_N/a0, rho=sqrt(x)
  → 闭合 g=F(w), w=x+g*sqrt(x) → a0eff=g^2 a0
  → V_pred^2 = V_bar^2 + g*V_geo^2,  V_geo^2 = R*sqrt(g_N a0)
  → 把 V_pred 当“观测”做 McGaugh RAR 拟合 → 表观 a0。

厚度：sech^2 垂向分布（z0/Rd=0.10,0.15,0.20），Hankel 积分用正确的
Laplace 因子 P(a)=∫_0^∞ sech²t e^{-a t} dt（不是 Fourier 变换 πa/sinh）。
另给出细质量块直接求和与连续极限的对照。

运行：python forward_ngc6503_twopi.py
"""
import numpy as np
from scipy.special import j0, j1
from scipy.optimize import minimize_scalar, lsq_linear
import channel_decomp_v2 as cd

Z0 = 64.84 / 70.85              # 共享时间—视界通道重整化因子
A0 = 2.042625406e-10 * Z0       # 物理基准 a0_bg = Z0 c^2/Rp
Gk = 4.30091e-6          # kpc (km/s)^2 / Msun
KPC = 3.085677581e19
GAL = 'NGC6503'
RD = 2.16                # kpc (SPARC Table1)

# ---------- 闭合（1a 三参代表锚定） ----------
SB, W0, NN = 2/np.pi, 1.88984227, 1.95016037   # 物理基准主闭合参数

def g_closure(x):
    g = np.full_like(np.asarray(x, float), 0.5)
    for _ in range(600):
        w = x + g * np.sqrt(x)
        gn = SB / (1.0 + (w / W0) ** NN)
        g = 0.5 * g + 0.5 * gn
    return g

# ---------- 正确的 sech^2 Laplace 因子 ----------
_tg, _wg = np.polynomial.legendre.leggauss(200)
_tg = (_tg + 1) * 15.0; _wg = _wg * 15.0
_s2 = 1.0 / np.cosh(_tg) ** 2
def P_sech2(a):
    a = np.atleast_1d(a)
    return np.array([np.sum(_wg * _s2 * np.exp(-aa * _tg)) for aa in a])

# ---------- 读 NGC6503 ----------
def load_gal():
    rows = [r for r in cd.load() if r[0] == GAL]
    a = np.array([r[1:] for r in rows], float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], a[:, 5], a[:, 6]

def build_sigma(R, Vg, SBd, N=300, Rmax=30.0):
    """Σ_star 由 SBdisk 对数插值（内/外指数外推）；Σ_gas 由 Vgas 反演（薄盘 Hankel，光滑正则）。"""
    edges = np.linspace(0, Rmax, N + 1); rc = 0.5 * (edges[1:] + edges[:-1]); dr = edges[1] - edges[0]
    pos = SBd > 0
    sd = np.exp(np.interp(rc, R[pos], np.log(SBd[pos]))) * 0.5 * 1e6
    sl_in = (np.log(SBd[pos][1]) - np.log(SBd[pos][0])) / (R[pos][1] - R[pos][0])
    m = rc < R[pos][0]
    sd[m] = np.exp(np.log(SBd[pos][0]) + sl_in * (rc[m] - R[pos][0])) * 0.5 * 1e6
    k0 = np.where(pos)[0][-1]
    sl_out = np.polyfit(R[pos][-5:], np.log(SBd[pos][-5:]), 1)[0]
    m = rc > R[pos][k0]
    sd[m] = np.exp(np.log(SBd[pos][k0]) + sl_out * (rc[m] - R[pos][k0])) * 0.5 * 1e6

    # gas inversion
    Ng = 80; red = np.linspace(0, 40, Ng + 1); rg = 0.5 * (red[1:] + red[:-1])
    nk = 1000; kk = np.linspace(1e-3, 20, nk); wk = np.gradient(kk)
    A = np.zeros((nk, Ng))
    for j in range(Ng):
        a0_, b0_ = red[j], red[j + 1]
        A[:, j] = (b0_ * j1(kk * b0_) - a0_ * j1(kk * a0_)) / kk
    B = np.zeros((len(R), nk))
    for i, RR in enumerate(R):
        B[i] = 2 * np.pi * Gk * RR * kk * j1(kk * RR) * wk
    K = B @ A; cn = np.linalg.norm(K, axis=0); Kn = K / cn[None, :]
    D = np.zeros((Ng - 2, Ng))
    for j in range(Ng - 2):
        D[j, j] = 1; D[j, j + 1] = -2; D[j, j + 2] = 1
    res = lsq_linear(np.vstack([Kn, 3.0 * D]), np.concatenate([Vg ** 2, np.zeros(Ng - 2)]), bounds=(0, np.inf))
    sg_r = res.x / cn
    pred = K @ sg_r
    sg = np.interp(rc, rg, sg_r)
    return rc, sd, sg, np.sqrt(np.mean((np.sqrt(pred) - Vg) ** 2))

def hankel_V2(Rq, rc, S, z0=0.0, kmax=40.0, nk=3000):
    k = np.linspace(1e-4, kmax, nk)
    Sk = np.array([np.trapezoid(S * j0(kk * rc) * rc, rc) for kk in k])
    F = P_sech2(k * z0) if z0 > 0 else np.ones_like(k)
    return np.array([2 * np.pi * Gk * RR * np.trapezoid(k * j1(k * RR) * Sk * F, k) for RR in Rq])

def rar_fit(V2, R, gN, kind='lin'):
    go = V2 * 1e6 / (R * KPC)
    def chi(la):
        nu = 1.0 / (1.0 - np.exp(-np.sqrt(gN / 10 ** la)))
        if kind == 'lin': return np.sum((go - gN * nu) ** 2)
        return np.sum((np.log(go) - np.log(gN * nu)) ** 2)
    return 10 ** minimize_scalar(chi, bounds=(-11.5, -9.5), method='bounded').x

def forward(Vb2, R):
    gN = Vb2 * 1e6 / (R * KPC); x = gN / A0
    g = g_closure(x)
    Vgeo2 = R * KPC * np.sqrt(gN * A0) / 1e6
    Vp2 = Vb2 + g * Vgeo2
    return gN, x, g, Vgeo2, Vp2

if __name__ == '__main__':
    R, Vobs, Vgas, Vdisk, Vbul, SBd, SBb = load_gal()
    Vb2_sparc = Vgas ** 2 + 0.5 * Vdisk ** 2
    rc, sd, sg, gas_rms = build_sigma(R, Vgas, SBd)
    S = sd + sg
    print('NGC6503: N=%d, R=%.2f-%.2f kpc, Rd=%.2f, Vflat=%.1f, MHI=1.744e9 (x1.33=2.32e9)' % (len(R), R[0], R[-1], RD, 116.3))
    print('Sigma: Mstar=%.3e  Mgas=%.3e  (gas inversion rms %.2f km/s)' % (
        np.sum(2 * np.pi * rc * sd * (rc[1] - rc[0])), np.sum(2 * np.pi * rc * sg * (rc[1] - rc[0])), gas_rms))
    v2s = hankel_V2(R, rc, S, 0.0)
    print('thin reconstruction V(Sigma)/Vbar(SPARC): median %.4f  rms %.2f km/s' % (
        np.median(np.sqrt(v2s / Vb2_sparc)), np.sqrt(np.mean((np.sqrt(v2s) - np.sqrt(Vb2_sparc)) ** 2))))

    # ---- forward: baseline (SPARC mass model, thin) ----
    gN, x, g, Vgeo2, Vp2 = forward(Vb2_sparc, R)
    a_lin = rar_fit(Vp2, R, gN, 'lin'); a_log = rar_fit(Vp2, R, gN, 'log')
    a_lin_obs = rar_fit(Vobs ** 2, R, gN, 'lin'); a_log_obs = rar_fit(Vobs ** 2, R, gN, 'log')
    print('\n== 正向预测（薄盘基线, SPARC 质量模型列） ==')
    print('g: min %.3f  median %.3f  max %.3f' % (g.min(), np.median(g), g.max()))
    print('a0eff=g^2 a0: median %.3e (= %.3f a0)  range %.3e..%.3e' % (
        np.median(g) ** 2 * A0, np.median(g) ** 2, (g.min() ** 2) * A0, (g.max() ** 2) * A0))
    print('RAR fit to V_pred: lin %.3e (%.3f a0)  log %.3e' % (a_lin, a_lin / A0, a_log))
    print('RAR fit to V_obs : lin %.3e (%.3f a0)  log %.3e' % (a_lin_obs, a_lin_obs / A0, a_log_obs))
    print('V_pred/V_obs: median %.3f  rms %.3f' % (np.median(np.sqrt(Vp2) / Vobs), np.sqrt(np.mean((np.sqrt(Vp2) / Vobs - 1) ** 2))))

    print('\n R[kpc]  Vbar  x      rho   g     a0eff[1e-10]  Vgeo  Vpred  Vobs')
    for i in range(0, len(R), 4):
        print('%6.2f %6.1f %6.3f %5.3f %5.3f %8.3f %10.1f %6.1f %6.1f' % (
            R[i], np.sqrt(Vb2_sparc[i]), x[i], np.sqrt(x[i]), g[i], g[i] ** 2 * A0 * 1e10,
            np.sqrt(Vgeo2[i]), np.sqrt(Vp2[i]), Vobs[i]))

    # ---- thickness ----
    print('\n== 厚度修正（sech^2, z0/Rd=0.10/0.15/0.20） ==')
    v0 = hankel_V2(R, rc, S, 0.0)
    ref = Vb2_sparc
    for zr in (0.10, 0.15, 0.20):
        vt = hankel_V2(R, rc, S, zr * RD)
        ratio = vt / v0
        Vb2_t = ref * ratio
        gNt, xt, gt, Vgeo2t, Vp2t = forward(Vb2_t, R)
        a_t = rar_fit(Vp2t, R, gNt, 'lin'); al_t = rar_fit(Vp2t, R, gNt, 'log')
        i1 = np.argmin(abs(R - RD)); i2 = np.argmin(abs(R - 2 * RD)); i3 = np.argmin(abs(R - 3 * RD))
        print('z0/Rd=%.2f: dV/V @1,2,3Rd = %+.3f%% %+.3f%% %+.3f%%  | min %.3f max %.3f' % (
            zr, (np.sqrt(ratio[i1]) - 1) * 100, (np.sqrt(ratio[i2]) - 1) * 100, (np.sqrt(ratio[i3]) - 1) * 100,
            np.sqrt(ratio).min(), np.sqrt(ratio).max()))
        print('   a0eff median %+.3f%% | RAR(lin) %+.3f%% -> %.3e | RAR(log) %+.3f%% -> %.3e' % (
            (np.median(gt) ** 2 / np.median(g) ** 2 - 1) * 100,
            (a_t / a_lin - 1) * 100, a_t, (al_t / a_log - 1) * 100, al_t))

    # ---- six rules robustness ----
    print('\n== 六规则稳健性（同一质量模型） ==')
    rules = {
        'G1': lambda x: 0.665 / (1 + 0.482 * np.sqrt(x)),
        'G2': lambda x: 0.626 / (1 + 0.574 * x),
        'G3': lambda x: 0.629 / (1 + (x / 1.927) ** 0.914),
        'G4': lambda x: 0.661 / (1 + 0.07 * np.sqrt(x)) ** 6.0,
        'G5': g_closure,
        'G6': lambda x: 0.660 * np.exp(-0.411 * np.sqrt(x)),
    }
    for k, f in rules.items():
        gg = f(x); vp2 = Vb2_sparc + gg * Vgeo2
        print('%s: g_med %.3f  aRAR(lin) %.3e' % (k, np.median(gg), rar_fit(vp2, R, gN, 'lin')))

    # ---- mass-block direct sum check (sech2, z0/Rd=0.15) at one radius ----
    print('\n== 质量块直接求和 vs 连续极限（R=1.52 kpc, z0=0.15Rd, 指数盘核对） ==')
    try:
        from thick_block_field_probe import thick_field
    except ImportError:
        print('  （可选辅助模块 thick_block_field_probe 未随公开仓库发布，跳过直接求和核对）')
        thick_field = None
    if thick_field is not None:
        Rchk = 1.52
        for N in (300, 600, 1200):
            ed = np.linspace(0, 30, N + 1); rcc = 0.5 * (ed[1:] + ed[:-1])
            Sexp = 1e7 * np.exp(-rcc / RD)
            gblk = thick_field(np.array([Rchk]), rcc, Sexp, 0.15 * RD, nz=128)
            print('  N_block=%4d -> V=%.3f km/s' % (N, np.sqrt(-gblk[0] * Rchk)))
        print('  continuum (Hankel+correct P) = %.3f km/s' % np.sqrt(hankel_V2(np.array([Rchk]), ed[:-1] + 0.5 * (ed[1] - ed[0]), 1e7 * np.exp(-(ed[:-1] + 0.5 * (ed[1] - ed[0])) / RD), 0.15 * RD)[0]))
