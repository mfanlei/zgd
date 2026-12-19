#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""宽双星相位平均预言：物理基准、正确闭合、局域环境修正后的版本。C 表复用。"""
import numpy as np
from scipy.interpolate import CubicSpline
a0eff=4.229852e-11; EA=7.382245e-11; EB=1.037454e-10
lamA=9.5959; lamB=6.8282
sphys=np.array([6.7,10.0,13.4,20.1,26.8,33.5])
s=np.array([0.70,0.92,1.0,1.5,2.0,3.0,4.0,5.0])
C={0:[0.50964,0.59630,0.61716,0.68733,0.70878,0.71707,0.70889,0.68739],
   30:[0.50315,0.59066,0.61616,0.69727,0.72831,0.73470,0.72808,0.72488],
   45:[0.49629,0.58632,0.61192,0.70442,0.74355,0.75876,0.75599,0.75117],
   60:[0.49073,0.58071,0.60695,0.70945,0.75564,0.78352,0.78581,0.78833],
   90:[0.48556,0.57509,0.60168,0.71128,0.76591,0.80882,0.82028,0.82936]}
C={b:np.array(v) for b,v in C.items()}; spl={b:CubicSpline(s,C[b]) for b in C}
for name,E,lam,pref in [('A_closure',EA,lamA,a0eff/EA),('B_gaia_minus_gN',EB,lamB,a0eff/EB)]:
    print(f'=== {name}: E={E:.6e} pref={pref:.4f} lambda={lam:.4f} kau')
    print(' s(kau)  s/lambda   gamma(0) gamma(45) gamma(90)   range')
    for sp in sphys:
        x=sp/lam; xc=min(max(x,0.70),5.0)
        vals={b:1+pref*spl[b](xc) for b in C}
        print(f' {sp:6.1f}  {x:8.3f}  {vals[0]:9.4f} {vals[45]:9.4f} {vals[90]:9.4f}  {min(vals.values()):.4f}--{max(vals.values()):.4f}'+(' (clamp .70)' if x<.70 else ''))
print('\nC table gamma ranges for route A at exact table x:')
for sp,xx in zip(s,[0.70,0.92,1.0,1.5,2.0,3.0,4.0,5.0]):
    vals=[1+(a0eff/EA)*C[b][i] for i,b in enumerate(C) for i2 in [None] if False]
    vv=[1+(a0eff/EA)*C[b][list(C).index(b)] for b in C] if False else [1+(a0eff/EA)*C[b][np.where(s==xx)[0][0]] for b in C]
    print(f' x={xx:4.2f} gamma {min(vv):.4f}--{max(vv):.4f}')
print('\nCbar at table exact (for appendix table):')
for i,xx in enumerate(s):
    print(f' x={xx:4.2f} Cbar: '+' '.join(f'{C[b][i]:.5f}' for b in [0,30,45,60,90])+f'  gammaA {1+(a0eff/EA)*min(C[b][i] for b in C):.4f}--{1+(a0eff/EA)*max(C[b][i] for b in C):.4f}')
