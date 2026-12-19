#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forward_geo_twopi.py — sec:forward_geo 的 2/pi 主口径重算（物理基准）
================================================================
与 bookkeeping_exact.py 同管线（同盘、同账本、同 lam 匹配），把目标换成
物理基准 2/pi 主口径 (s_b=2/pi, w0=1.88984227, n=1.95016037) 的 F(w)/s_b，
并同列三参目标 (0.66294724, 2.43377107, 1.24114962) 作对照。

判据先写死：
  R1 目标 h_2pi(x)=F(w)/s_b：x=0.0093→0.6595 从 0.998 降到 0.758（±0.002）
  R2 报：raw rms、exact-book best rms/lam/cover/残差（2/pi 与 三参 各一套）
  R3 斜率 dln g_eff/dln x（fgas .3, rg 2, ss=2.5--5 raw）；同时报 exact-book 斜率
"""
import numpy as np
from scipy.special import j0, j1
import kappa_solver2 as ks
from disk_family_scan import profile
from disk_gas_scan import make_disk_gas

Z0 = 64.84 / 70.85
BX = np.array([0.0085, 0.0133, 0.0205, 0.0314, 0.0486, 0.0796, 0.1425, 0.2794, 0.6036]) / Z0
PARAMS = {
    "三参": (0.66294724, 2.43377107, 1.24114962),
    "2/pi": (2 / np.pi, 1.88984227, 1.95016037),
}

def g_cl(x, sb, w0, n):
    g = 0.5
    for _ in range(400):
        w = x + g*np.sqrt(x); gn = sb/(1+(w/w0)**n)
        if abs(gn-g) < 1e-14: break
        g = 0.5*(g+gn)
    return g

def target(sb, w0, n):
    return np.array([g_cl(x, sb, w0, n)/sb for x in BX])

def hankel_V2(Rs, rc, Sigma, q, kmax=40.0, nk=3000):
    k = np.linspace(1e-4, kmax, nk)
    Sk = np.array([np.trapezoid(Sigma*j0(kk*rc)*rc, rc) for kk in k])
    F = 1.0/(1.0+k*q)   # Laplace 垂直因子（指数盘 exp(-|z|/q)），非 Fourier 因子
    return np.array([2*np.pi*RR*np.trapezoid(k*j1(k*RR)*Sk*F, k) for RR in Rs])

def bestlam(xx, gg, BH):
    o = np.argsort(xx); best = (9, None, 0, None)
    for lam in np.logspace(-0.6, 1.4, 400):
        hm = np.interp(BX, lam*xx[o], gg[o], left=np.nan, right=np.nan)
        m = ~np.isnan(hm)
        if m.sum() < 4: continue
        rms = np.sqrt(np.mean((hm[m]-BH[m])**2))
        if rms < best[0]: best = (rms, lam, int(m.sum()), hm, m)
    return best

out = []
def P(s=""): out.append(s); print(s)

h = 0.04
N = int(round(12/h))
g = ks.Grid(N, h, 3.0)
rho = make_disk_gas(g, 1/6, 0.30, 2.0)
U, info = ks.solve(g, rho, verbose=False)
ss = np.linspace(0.8, 8.0, 145)
pr = profile(g, U, rho, ss)
ge = pr[:, 1]; Ms = pr[:, 2]; x_s = Ms/ss**2

Sig = 2.0*np.sum(rho, axis=1)*g.h
V2 = hankel_V2(ss, g.R, Sig, 1/6)
Meq = V2*ss
ratio = np.sqrt(Ms/Meq)
x_a = x_s*(Meq/Ms)
g_a = ge*ratio

P("p=3 解: conv=%s  ratio 中位 %.3f 范围 %.3f-%.3f" % (info.get('converged'), np.median(ratio), ratio.min(), ratio.max()))
P("full solver x_a range: %.4f--%.4f (%.1fx)" % (x_a.min(), x_a.max(), x_a.max()/x_a.min()))

for tag, (sb, w0, n) in PARAMS.items():
    BH = target(sb, w0, n)
    P("\n[%s] 目标 h: %s" % (tag, " ".join("%.3f" % v for v in BH)))
    # raw
    _, lam_r, cov_r, hm_r, m_r = bestlam(x_s, ge, BH)
    rms_r = np.sqrt(np.mean((hm_r[m_r]-BH[m_r])**2))
    P("  raw       best rms=%.3f lam=%.2f cover=%d/9" % (rms_r, lam_r, cov_r))
    # exact-book
    r, lam, cov, hm, m = bestlam(x_a, g_a, BH)
    res = hm[m]-BH[m]
    cov_x = BX[m]
    P("  exact-book best rms=%.3f lam=%.2f cover=%d/9  残差=%s" % (r, lam, cov, " ".join("%+.3f" % v for v in res)))
    P("  hm: %s" % " ".join("%.3f" % v for v in hm))
    P("  cover x range: %.4f--%.4f (%.2fx)" % (np.min(cov_x), np.max(cov_x), np.max(cov_x)/np.min(cov_x)))
    xs = np.logspace(np.log10(np.min(cov_x)), np.log10(np.max(cov_x)), 200)
    hh = np.array([g_cl(xx, sb, w0, n)/sb for xx in xs])
    P("  closure slope over cover: %.4f" % np.polyfit(np.log(xs), np.log(hh), 1)[0])

# 斜率：同时报告与 disk_gas_scan 同段的 raw 斜率，以及 exact-book 换算后的斜率
m_seg = (ss >= 2.5) & (ss <= 5.0)
sl_raw = np.polyfit(np.log(x_s[m_seg]), np.log(ge[m_seg]), 1)[0]
m_all = (x_a > 0.02) & (x_a < 0.25)
sl = np.polyfit(np.log(x_a[m_all]), np.log(g_a[m_all]), 1)[0]
P("\n斜率 dln g/dln x（ss=2.5--5, raw）= %.4f" % sl_raw)
P("斜率 dln g/dln x（0.02<x<0.25, exact-book）= %.4f" % sl)

# 附加盘族扫描：统一用 145 点 ss 采样（与上面 -0.070 同一口径）
def slope_rho(rho):
    U2, info2 = ks.solve(g, rho, verbose=False)
    pr2 = profile(g, U2, rho, ss)
    x2 = pr2[:, 2] / ss**2
    m2 = (ss >= 2.5) & (ss <= 5.0)
    return float(np.polyfit(np.log(x2[m2]), np.log(pr2[:, 1][m2]), 1)[0])

P("\n附加斜率扫描（同为 145 点采样，ss=2.5--5）:")
P("  fgas=0.50, rg=2Rd: %.4f" % slope_rho(make_disk_gas(g, 1/6, 0.50, 2.0)))
for beta in (0.90, 0.93):
    rho_b = (np.exp(-(g.RR**beta)) * np.exp(-np.abs(g.zz)/0.25))
    rho_b = rho_b / np.sum(rho_b * 2 * np.pi * g.RR * g.h * g.h) * 0.5
    P("  beta=%.2f (q=0.25, 无气体): %.4f" % (beta, slope_rho(rho_b)))
P("="*80)
open(__file__.replace(".py", ".log"), "w").write("\n".join(out)+"\n")