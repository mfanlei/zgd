#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
direction_flux.py — 方向论证的严格形式：通量守恒允许多少「朝内加强/朝外减弱」
====================================================================
作者论点（正确）：散度定理约束的是**闭合面通量**，不是某一点的径向分量。
    ∮ |g| g·dA = 4π G a0 M_enc
 只固定 ⟨|g| g_r⟩（球面平均）。面内可以被压低，只要别处被抬高。

本脚本回答三问：
  Q1 要把面内 g_r 压低 40%，需要多大的方位角/极向各向异性？（精确解，不用小量近似）
  Q2 实际解 p=3 方程，长球构型能把面内压到多少？通量跑到哪去了？
  Q3 该压低在**深端 x→0（大半径）**是否存活？——1.70 倍缺口就住在那里。

判据（先写死）：
  D1 若某构型面内 g_eff <= 0.80 ⇒ 方向通道可容纳缺口
  D2 通量积分闭合到 1% 以内（否则数值不可信）
  D3 若 g_eff(s) 随 s 增大单调趋近 1 ⇒ 方向机制在深端**自动关闭**

用法：python direction_flux.py [N] [h]
"""
import sys, time
import numpy as np
import kappa_solver2 as ks

N = int(sys.argv[1]) if len(sys.argv) > 1 else 280
h = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
smax = N*h
print("网格 N=%d h=%.3f smax=%.1f" % (N, h, smax))

# ---------- Q1 精确各向异性需求（修正上一轮的小量近似误用） ----------
print("\n" + "="*88)
print("Q1  精确解：把面内 g_r 压低到 f 倍，需要多大的横向场比 ε = g_⊥/g_r")
print("="*88)
print("  通量锁定：g_r² √(1+ε²) = G a0 M/r²  ⇒  f = (1+ε²)^(-1/4)")
for f in [0.90, 0.80, 0.70, 0.596]:
    eps = np.sqrt(f**-4-1)
    lin = np.sqrt(4*(1-f))          # 上一轮用的线性近似 ε≈√(4ΔF/F)
    print("    f=%.3f  精确 ε=%.3f   （线性近似给 %.3f，%s）"
          % (f, eps, lin, "有效" if eps < 0.5 else "**近似失效**"))
print("  注：上一轮报 ε=1.27 用了线性近似；精确值是 2.63。")
print("     ε=2.63 意味着横向场是径向场的 2.6 倍——盘星系 midplane 由对称性 ε=0。")

# ---------- Q2/Q3 实际解 ----------
def make_ellipsoid(g, q_z, n=2.5):
    m2 = g.RR**2 + (g.zz/q_z)**2
    rho = (1.0+m2)**(-n)
    rho *= 0.5/np.sum(rho*2*np.pi*g.RR*g.h*g.h)
    return rho

def grad_field(g, U):
    P = U.reshape(g.N, g.N)
    dR = np.gradient(P, g.h, axis=0)
    dz = np.gradient(P, g.h, axis=1)
    return dR, dz

def bilin(A, g, Rq, zq):
    """A[iR,iz] 定义在 cell center (i+.5)h,(j+.5)h"""
    a = Rq/g.h-0.5; b = zq/g.h-0.5
    i = np.clip(np.floor(a).astype(int), 0, g.N-2)
    j = np.clip(np.floor(b).astype(int), 0, g.N-2)
    ta = np.clip(a-i, 0, 1); tb = np.clip(b-j, 0, 1)
    return (A[i, j]*(1-ta)*(1-tb) + A[i+1, j]*ta*(1-tb)
            + A[i, j+1]*(1-ta)*tb + A[i+1, j+1]*ta*tb)

def angular(g, U, rho, s, nth=181):
    dR, dz = grad_field(g, U)
    th = np.linspace(1e-4, np.pi/2-1e-4, nth)     # 0=极, π/2=赤道面
    Rq = s*np.sin(th); zq = s*np.cos(th)
    gR = bilin(dR, g, Rq, zq); gz = bilin(dz, g, Rq, zq)
    mag = np.sqrt(gR**2+gz**2)
    gr = (gR*np.sin(th)+gz*np.cos(th))
    Dr = mag*gr
    Mt = ks.Menc_tilde(g, rho, s)
    mean = np.trapezoid(Dr*np.sin(th), th)         # ∫sin=1
    sph = Mt/s**2
    return th, Dr, mean, sph, abs(gr[-1]), Mt

QS = [float(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 else [1.0, 3.0, 6.0, 10.0]
SP = [float(v) for v in sys.argv[4].split(',')] if len(sys.argv) > 4 else [3.0, 5.0, 8.0, 12.0]
print("\n" + "="*88)
print("Q2/Q3  解 p=3：面内 g_eff = s·g_r/√M_enc（=1 即球对称值）")
print("="*88)
print("  %-6s %s" % ("q_z", "  ".join("s=%-6.1f" % s for s in SP)))
store = {}
t0 = time.time()
for q in QS:
    g = ks.Grid(N, h, 3.0)
    rho = make_ellipsoid(g, q)
    U, info = ks.solve(g, rho, verbose=False)
    vals = []
    for s in SP:
        th, Dr, mean, sph, gr_plane, Mt = angular(g, U, rho, s)
        geff = s*gr_plane/np.sqrt(Mt)
        vals.append(geff)
        store[(q, s)] = (th, Dr, mean, sph, geff)
    print("  %-6.1f %s" % (q, "  ".join("%-8.4f" % v for v in vals)))
print("  用时 %.1f s" % (time.time()-t0))

print("\n  判据 D2（通量闭合 <=1%）与角向再分配：q_z=max, s=8")
th, Dr, mean, sph, geff = store[(QS[-1], 8.0)]
print("    ⟨D_r⟩数值=%.5e   M_enc/s²=%.5e   闭合偏差 %.2f%%"
      % (mean, sph, 100*abs(mean/sph-1)))
for deg in [0, 20, 40, 60, 80, 90]:
    k = np.argmin(abs(th-np.radians(deg)))
    print("      θ=%2d°（%s）  D_r/⟨D_r⟩ = %.3f"
          % (deg, "极" if deg == 0 else ("赤道面" if deg == 90 else "中"), Dr[k]/mean))

print("\n  判据 D1（是否存在 g_eff<=0.80）：最小值 %.4f ⇒ %s"
      % (min(v[4] for v in store.values()),
         "可达" if min(v[4] for v in store.values()) <= 0.80 else "**不可达**"))
print("  判据 D3（深端是否自动关闭）：q_z=max 沿 s =",
      "  ".join("%.4f" % store[(QS[-1], s)][4] for s in SP))