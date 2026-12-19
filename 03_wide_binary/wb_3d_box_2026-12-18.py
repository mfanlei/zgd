#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wb_3d_box_2026-12-18.py — 箱长依赖与近距反转复核
================================================
目的：
  (A) 检验 s=3,4,5 lambda 的平行/垂直响应是否受 L=8 箱边界影响；
  (B) 复核 s=1 lambda 处 C_par < C_perp 的反转是否真实。
用法：python wb_3d_box_2026-12-18.py A|B
"""
import sys, time
import importlib.util, os
HERE = os.path.dirname(os.path.abspath(__file__))
import numpy as np

spec = importlib.util.spec_from_file_location('scan', os.path.join(HERE,'wb_3d_scan_2026-12-18.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

def case(N, L, sigma, ss, tag):
    t0 = time.time()
    S = m.Solver3D(N=N, L=L, sigma=sigma, maxit=260)
    par = S.pair_case(0.0, s=ss)
    perp = S.pair_case(90.0, s=ss)
    print(f"[{tag}] N={N} L={L} h={S.h:.4f} sigma={sigma} s={ss:.1f}lam | "
          f"par C={par['C']:.5f} (res {par['res']:.1e}) | "
          f"perp C={perp['C']:.5f} (res {perp['res']:.1e}) | "
          f"time={time.time()-t0:.0f}s", flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'A'
    if mode == 'A':
        for ss in (3.0, 4.0, 5.0):
            case(129, 12.0, 0.35, ss, 'boxL12')
    elif mode == 'B':
        for ss in (1.0, 1.5):
            case(129, 8.0, 0.25, ss, 'small-s')
    else:
        raise SystemExit('mode A|B')