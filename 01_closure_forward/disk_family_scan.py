#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
disk_family_scan.py — 薄盘族：g_eff(x) 的符号与斜率
====================================================
给定「常底」s_b 后，局部层要交 h(x)=g/s_b（x~.0085-.6 上 h .99→.74，斜率 -0.07..-0.10）。
本脚本扫指数盘族（z_d/Rd, 核球占比, …）的 g_eff(s) 与 dln g/dln x 符号。
x ∝ M_enc(s)/s^2 （比例常数不影响斜率）。
"""
import numpy as np, time
import kappa_solver2 as ks

def profile(g, U, rho, ss):
    P = U.reshape(g.N, g.N); out=[]
    for s in ss:
        i = int(round(s/g.h-0.5)); i = min(max(i,1), g.N-2)
        d = (P[i+1,0]-P[i-1,0])/(2*g.h)
        m = ks.Menc_tilde(g, rho, s)
        out.append((s, s*d/np.sqrt(max(m,1e-30)), m))
    return np.array(out)

def run(q, mb, h=0.04, smax=12.0):
    N = int(round(smax/h))
    g = ks.Grid(N, h, 3.0)
    rho = ks.make_disk(g, q, Mb_frac=mb, Rd_over_unit=1.0, s_b=1/3)
    t=time.time(); U, info = ks.solve(g, rho, verbose=False); dt=time.time()-t
    ss = np.array([1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,6.0])
    pr = profile(g, U, rho, ss)
    x = pr[:,2]/pr[:,0]**2
    lg, lx = np.log(pr[:,1]), np.log(x)
    # 斜率用 s=2.5..5 段
    m = (ss>=2.5)&(ss<=5.0)
    sl = np.polyfit(lx[m], lg[m], 1)[0]
    return dict(q=q, mb=mb, g=pr[:,1], s=ss, x=x/s[0] if False else x, slope=sl, dt=dt,
                conv=info.get('converged'), pic=info.get('picard'))

if __name__ == "__main__":
    print("%6s %5s %8s %8s %8s %10s %7s"%("q=zd/Rd","Mb","g(s=2)","g(s=3)","g(s=5)","slope","conv"))
    for mb in (0.0, 0.2, 0.4):
        for q in (0.06, 0.083, 0.125, 0.167, 0.25):
            r = run(q, mb)
            print("%6.3f %5.1f %8.3f %8.3f %8.3f %10.4f %7s"%(
                q, mb, r['g'][1], r['g'][3], r['g'][7], r['slope'], r['conv']), flush=True)
