#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
k_achievable_range.py — k 的可达区间：p=3 方程能否给出 0.79？
====================================================================
待决问题（作者已定方法论）：
  k（≡ 逐星系提取的 g）是同一个对象。若能从 p=3 方程算出 0.79，
  则 1.70 倍被导出；若算不出（在任何物理可实现的构型下都 >0.85），
  则"k 是经验输入"被证明——两种结果都是解决。

做法：固定总质量，扫源轴比 q_z = c/a（0.1 扁盘 → 3.0 长球），
      解无量纲 p=3 方程，在赤道面多个半径读 g_eff = s|∂_s u|/√M̃。
      该量正是"实际几何场 / 球对称包围质量场"，即 k_eff。

判据（先写死）：
  R1 若 min over (q_z, s) 的 g_eff < 0.85  ⇒ 0.79 在可达区间内（需细扫）
  R2 若所有构型 g_eff 都 ≥ 0.85        ⇒ k=0.79 不能由 p=3 几何给出
  R3 球对称 q_z=1 必须给 1.000（自检）

用法：python k_achievable_range.py [h] [N]
"""
import sys, time
import numpy as np
import kappa_solver2 as ks

def make_ellipsoid(g, q_z, n=2.5):
    """椭球 Plummer：ρ ∝ (1+m²)^{-n},  m²=R²+(z/q_z)² ；R 方向标长=1"""
    m2 = g.RR**2 + (g.zz/q_z)**2
    rho = (1.0+m2)**(-n)
    rho *= 0.5/np.sum(rho*2*np.pi*g.RR*g.h*g.h)
    return rho

h = float(sys.argv[1]) if len(sys.argv) > 1 else 0.08
N = int(sys.argv[2]) if len(sys.argv) > 2 else 350
smax = N*h
print("网格 N=%d h=%.3f  smax=%.1f（R 方向标长=1）" % (N, h, smax))

QS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
S_PROBE = [3.0, 5.0, 8.0]
rows = []
t0 = time.time()
for q in QS:
    g = ks.Grid(N, h, 3.0)          # Lu 不进入无量纲解
    rho = make_ellipsoid(g, q)
    U, info = ks.solve(g, rho, verbose=False)
    out = []
    for s in S_PROBE:
        if s > 0.85*smax:
            out.append(np.nan); continue
        d = ks.kappa_at(g, U, rho, s)
        out.append(d['g_eff'])
    rows.append((q, out))
    print("  q_z=%.1f  g_eff(3,5,8)=%s  conv=%s  %.0fs"
          % (q, "  ".join("%.4f" % x if np.isfinite(x) else "  --  " for x in out),
             info.get('converged', '?'), time.time()-t0), flush=True)

print("\n" + "="*78)
print("汇总：k_eff = 实际几何场 / 球对称包围质量场")
print("="*78)
print("  %6s %10s %10s %10s %10s" % ("q_z=c/a", "s=3", "s=5", "s=8", "形状"))
for q, out in rows:
    sh = "扁(盘)" if q < 0.95 else ("球" if q < 1.05 else "长")
    print("  %6.2f %10.4f %10.4f %10.4f %10s"
          % (q, out[0], out[1], out[2], sh))

allv = np.array([x for _, o in rows for x in o if np.isfinite(x)])
print("\n  全体 min = %.4f   max = %.4f   中位 = %.4f"
      % (allv.min(), allv.max(), np.median(allv)))
sph = [o for q, o in rows if abs(q-1.0) < 1e-9][0]
print("  R3 自检：球对称 q_z=1 给 %.4f / %.4f / %.4f（应全为 1.000）"
      % (sph[0], sph[1], sph[2]))

print("\n  R1/R2 判定：")
if allv.min() < 0.85:
    print("    min=%.3f < 0.85 ⇒ k=0.79 可能落在可达区间内，需细扫 q_z 与剖面"
          % allv.min())
else:
    print("    min=%.3f ≥ 0.85 ⇒ 孤立构型下 p=3 几何给不出 k=0.79；" % allv.min())
    print("    下一步只剩：沿对称轴加外场（把等势面拉成长球）这一条路。")