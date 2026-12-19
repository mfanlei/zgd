#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wb_stage2_s005_job.py — sigma=0.05 作业（可指定 omega 与 N,L）"""
import sys, time, importlib.util, numpy as np
spec = importlib.util.spec_from_file_location('scan', os.path.join(HERE,'wb_3d_scan_2026-12-18.py'))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
N=int(sys.argv[1]); L=float(sys.argv[2]); sig=float(sys.argv[3]); ss=float(sys.argv[4]); om=float(sys.argv[5]); tag=sys.argv[6]
S=m.Solver3D(N=N,L=L,sigma=sig,omega=om,maxit=400,tol_rel=1e-5)
t0=time.time(); par=S.pair_case(0.0,s=ss); ip,rp=S.last_iter,S.last_relres
perp=S.pair_case(90.0,s=ss); ie,re=S.last_iter,S.last_relres
print(f"{tag} N={N} L={L} h={S.h:.4f} sig={sig} omega={om} s={ss:.2f} | "
      f"par={par['C']:.5f} perp={perp['C']:.5f} gap={par['C']-perp['C']:+.5f} | "
      f"it={ip}/{ie} rel={rp:.1e}/{re:.1e} | t={time.time()-t0:.0f}s",flush=True)