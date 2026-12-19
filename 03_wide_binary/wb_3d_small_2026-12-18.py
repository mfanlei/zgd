#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wb_3d_small_2026-12-18.py — 小间距段（s<=2 lambda）的源宽外推
=============================================================
诊断表明：s~lambda 处的主要系统误差不是迭代残差（绝对残差相对源峰值仅 ~1e-9），
而是高斯源有限宽度 sigma 与网格 h。故在小箱（L=4）上用细网格扫描 sigma，
按 sigma^2 外推 sigma->0，得到点源极限下的 C_par / C_perp。

用法：python wb_3d_small_2026-12-18.py N L s_mode
  例：python wb_3d_small_2026-12-18.py 161 4 1.0
"""
import sys, time
import importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np

spec = importlib.util.spec_from_file_location('scan', os.path.join(HERE,'wb_3d_scan_2026-12-18.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def run(N, L, sigmas, ss):
    rows = []
    S = None
    for sig in sigmas:
        S = m.Solver3D(N=N, L=L, sigma=sig, maxit=300)
        t0 = time.time()
        par = S.pair_case(0.0, s=ss)
        perp = S.pair_case(90.0, s=ss)
        rows.append((sig, par['C'], perp['C'], par['res'], perp['res']))
        print(f"N={N} L={L} h={S.h:.4f} sig={sig:.3f} s={ss:.2f}lam | "
              f"par={par['C']:.5f} (res {par['res']:.1e}) | "
              f"perp={perp['C']:.5f} (res {perp['res']:.1e}) | t={time.time()-t0:.0f}s",
              flush=True)
    # sigma^2 -> 0 extrapolation (3 点最小二乘；2 点则线性)
    s2 = np.array([r[0]**2 for r in rows])
    for k, name in ((1, 'par'), (2, 'perp')):
        y = np.array([r[k] for r in rows])
        if len(rows) >= 3:
            A = np.vstack([np.ones_like(s2), s2, s2**2]).T
        else:
            A = np.vstack([np.ones_like(s2), s2]).T
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        print(f"  外推 sigma->0: C_{name} = {coef[0]:.5f}", flush=True)
    return rows

if __name__ == '__main__':
    N = int(sys.argv[1]); L = float(sys.argv[2]); ss = float(sys.argv[3])
    sig_list = [float(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else [0.15, 0.20, 0.25]
    run(N, L, sig_list, ss)