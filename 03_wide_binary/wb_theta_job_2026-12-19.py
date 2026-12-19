#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wb_theta_job_2026-12-19.py — 单角度取向响应计算
用法: python wb_theta_job_2026-12-19.py N L sigma s theta omega tag
"""
import sys, time, importlib.util
spec = importlib.util.spec_from_file_location('scan', os.path.join(HERE,'wb_3d_scan_2026-12-18.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

N = int(sys.argv[1]); L = float(sys.argv[2]); sig = float(sys.argv[3])
ss = float(sys.argv[4]); th = float(sys.argv[5]); om = float(sys.argv[6]); tag = sys.argv[7]
S = m.Solver3D(N=N, L=L, sigma=sig, omega=om, maxit=400, tol_rel=1e-5)
t0 = time.time()
r = S.pair_case(th, s=ss)
print(f"{tag} N={N} L={L} sig={sig} s={ss:.2f} th={th:5.1f} | C={r['C']:.5f} | "
      f"it={S.last_iter} rel={S.last_relres:.1e} | t={time.time()-t0:.0f}s", flush=True)