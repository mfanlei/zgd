#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""B2 的 2/pi 主口径重跑（D7）
接口与 b2_a0app_rerun.py 完全一致（同数据、同 RAR 拟合），物理基准主闭合参数 (s_b, w0, n) = (2/pi, 1.88984227, 1.95016037)；并同列三参 (0.66294724, 2.43377107, 1.24114962) 作对照。
"""
import numpy as np
from scipy.optimize import minimize_scalar
import channel_decomp_v2 as cd

Z0 = 64.84/70.85
A0 = 2.042625406e-10 * Z0   # 物理基准 a0_bg
KPC = 3.085677581e19
TWO = (2/np.pi, 1.88984227, 1.95016037)
NEW = (0.66294724, 2.43377107, 1.24114962)


def g_closure(x, sb, w0, n):
    x = np.asarray(x, float)
    g = np.full_like(x, 0.5); sq = np.sqrt(np.maximum(x, 0.0))
    for _ in range(600):
        w = x + g * sq
        g = 0.5 * g + 0.5 * (sb / (1.0 + (w / w0) ** n))
    return g


def rar_fit(V2, R, gN):
    go = V2 * 1e6 / (R * KPC)
    def chi(la):
        nu = 1.0 / (1.0 - np.exp(-np.sqrt(gN / 10 ** la)))
        return np.sum((go - gN * nu) ** 2)
    return 10 ** minimize_scalar(chi, bounds=(-11.5, -9.5), method='bounded').x


def run(anchor):
    sb, w0, n = anchor
    rows = cd.load(); by = {}
    for r in rows: by.setdefault(r[0], []).append(r)
    a_hat = []; V2s = []; Rs = []; gNs = []
    for gid, rr in by.items():
        if len(rr) < 3: continue
        R = np.array([q[1] for q in rr]); Vo = np.array([q[2] for q in rr])
        Vg = np.array([q[3] for q in rr]); Vd = np.array([q[4] for q in rr]); Vb = np.array([q[5] for q in rr])
        if np.any(Vo <= 0): continue
        Vb2 = Vg**2 + 0.5*Vd**2 + 0.7*Vb**2
        gN = Vb2 * 1e6 / (R * KPC)
        if np.any(gN <= 0): continue
        x = gN / A0
        g = g_closure(x, sb, w0, n)
        Vgeo2 = R * KPC * np.sqrt(gN * A0) / 1e6
        Vp2 = Vb2 + g * Vgeo2
        a_hat.append(rar_fit(Vp2, R, gN))
        V2s.append(Vp2); Rs.append(R); gNs.append(gN)
    a_hat = np.array(a_hat)
    a_pool = rar_fit(np.concatenate(V2s), np.concatenate(Rs), np.concatenate(gNs))
    med = np.median(a_hat); p16, p84 = np.percentile(a_hat, [16, 84])
    print('anchor', anchor, 'N=', len(a_hat))
    print('  per-galaxy a_hat: median %.4f  p16 %.4f  p84 %.4f  (1e-10)' % (med*1e10, p16*1e10, p84*1e10))
    print('  pooled: %.4f  (1e-10)' % (a_pool*1e10))
    return a_hat


def single_disk(anchor):
    from scipy.special import i0, k0, i1, k1
    sb, w0, n = anchor
    def v2disk(y): return 4*np.pi*y**2*(i0(y)*k0(y)-i1(y)*k1(y))
    Rd = 2.33; vref = v2disk(4.0); Vout = 45.5
    Rs = np.logspace(np.log10(0.5), np.log10(12), 60)
    Vb2 = Vout**2 * v2disk(Rs/(2*Rd))/vref
    gN = Vb2*1e6/(Rs*KPC); x = gN/A0
    g = g_closure(x, sb, w0, n)
    Vgeo2 = Rs*KPC*np.sqrt(gN*A0)/1e6
    Vp2 = Vb2 + g*Vgeo2
    a_all = rar_fit(Vp2, Rs, gN)
    m = Rs >= np.percentile(Rs, 70)
    a_out = rar_fit(Vp2[m], Rs[m], gN[m])
    return a_all, a_out


if __name__ == "__main__":
    for nm, an in (('TWOPI', TWO), ('NEW', NEW)):
        run(an)
        a_all, a_out = single_disk(an)
        print('  single ideal disk (%s): full %.4f  outer70 %.4f  (1e-10)' % (nm, a_all*1e10, a_out*1e10))