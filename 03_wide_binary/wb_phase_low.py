#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Phase-average Cbar for the new low-s/lambda points s=0.70 and 0.92, using the same method as wb_phase_avg_final."""
import os, re, numpy as np
from scipy.interpolate import CubicSpline

def parse(fn):
    rows={}
    for ln in open(fn):
        m=re.search(r's=([0-9.]+)\s+th=\s*([0-9.]+).*?C=([0-9.]+)',ln)
        if m:
            s=round(float(m.group(1)),3); th=round(float(m.group(2)),3); C=float(m.group(3))
            rows.setdefault(s,{})[th]=C
    return rows
rows={}
HERE = os.path.dirname(os.path.abspath(__file__))
for fn in [os.path.join(HERE,"wb_theta_L6_N241_s070_extra_2026-12-19.log"),
           os.path.join(HERE,"wb_theta_L6_N241_s092_extra_2026-12-19.log")]:
    for s,d in parse(fn).items(): rows.setdefault(s,{}).update(d)
thetas=[0,15,30,45,60,75,90]; phi=np.linspace(0,2*np.pi,40001)
res={}
for s in sorted(rows):
    vals=np.array([rows[s][float(th)] for th in thetas])
    u=np.cos(np.deg2rad(thetas))**2
    cs=CubicSpline(u[::-1],vals[::-1])
    res[s]={}
    print(f'--- s={s:.2f} lam ---')
    for beta in (0,15,30,45,60,75,90):
        cth=np.sin(np.deg2rad(beta))*np.cos(phi); uu=np.clip(cth**2,0,1)
        cbar=np.trapezoid(cs(uu),phi)/(2*np.pi)
        res[s][beta]=cbar
        print(f'beta={beta:2d}  Cbar={cbar:.5f}')
