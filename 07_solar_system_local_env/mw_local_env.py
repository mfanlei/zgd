#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""mw_local_env_physical_2026-12-19.py — 物理基准+正确闭式的银河系局域环境"""
import numpy as np, math
from scipy.special import ellipk, i0, k0, i1, k1
from scipy.integrate import quad
from scipy.optimize import brentq
G=4.302e-6; R0=8.275; KPC_M=3.085677581491367e19
Z0=64.84/70.85; a0_old=2.042625406e-10; a0bg=Z0*a0_old
a0bg_astro=a0bg*KPC_M/1e6; Gaia=2.325857e-10
cells=dict(thin=dict(Sigma0=896.0e6,Rd=2.50),thick=dict(Sigma0=183.0e6,Rd=3.02),HI=dict(Sigma0=53.1e6,Rd=7.0,Rm=4.0),H2=dict(Sigma0=2180.0e6,Rd=1.5,Rm=12.0)); M_bulge=9.23e9
def v2_expdisk(R,S,Rd):
    y=R/(2*Rd); return 4*np.pi*G*S*Rd*y*y*(i0(y)*k0(y)-i1(y)*k1(y))
def sigma_gas(R,S,Rd,Rm): return S*np.exp(-Rm/R-R/Rd)
def pot(R,sf):
    def integ(r):
        dm=2*np.pi*r*sf(r); k2=min(4*R*r/(R+r)**2,1-1e-12)
        return dm*(2*G/(np.pi*(R+r)))*ellipk(k2)
    return -quad(integ,1e-5,80,limit=250)[0]
def v2_gas(R,S,Rd,Rm):
    d=.01; return (pot(R+d,lambda r:sigma_gas(r,S,Rd,Rm))-pot(R-d,lambda r:sigma_gas(r,S,Rd,Rm)))/(2*d)*R
def closure(x):
    sb=2/np.pi; w0=1.88984227; n=1.95016037
    return brentq(lambda g:g-sb/(1+((x+g*np.sqrt(x))/w0)**n),1e-8,2)
v2={'bulge':G*M_bulge/R0}
for k in ['thin','thick']: v2[k]=v2_expdisk(R0,cells[k]['Sigma0'],cells[k]['Rd'])
for k in ['HI','H2']: v2[k]=v2_gas(R0,cells[k]['Sigma0'],cells[k]['Rd'],cells[k]['Rm'])
v2bar=sum(v2.values()); vbar=np.sqrt(v2bar); gN=(vbar*1e3)**2/(R0*KPC_M); x=gN/a0bg; g=closure(x); a0eff=g*g*a0bg
E_A=g*math.sqrt(gN*a0bg); E_B=Gaia-gN
print("R0=%.3f Vbar=%.2f gN=%.6e x=%.4f g=%.5f a0eff=%.6e"%(R0,vbar,gN,x,g,a0eff))
print("E_A=%.6e ratio_A=%.4f E_B=%.6e ratio_B=%.4f"%(E_A,a0eff/E_A,E_B,a0eff/E_B))
print("g_req_B=%.4f  g_max_2pi=%.4f"%(E_B/math.sqrt(gN*a0bg), 2/np.pi))
print("lambda_A=%.4f kau  lambda_B=%.4f kau"%(6.693*math.sqrt(a0eff/a0_old)*(2.325857e-10/E_A),6.693*math.sqrt(a0eff/a0_old)*(2.325857e-10/E_B)))
