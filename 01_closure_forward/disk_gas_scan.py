#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""disk_gas_scan.py — 恒星指数盘 + 延展气体盘：g_eff(x) 的斜率"""
import numpy as np
import kappa_solver2 as ks
from disk_family_scan import profile

def make_disk_gas(g, q=1/6, fgas=0.3, rg=2.0):
    w = 2*np.pi*g.RR*g.h*g.h
    d = np.exp(-g.RR) * np.exp(-np.abs(g.zz)/q); d /= np.sum(d*w)*2
    gg = np.exp(-g.RR/rg) * np.exp(-np.abs(g.zz)/q); gg /= np.sum(gg*w)*2
    return (1-fgas)*d + fgas*gg

if __name__=="__main__":
    h=0.04; N=int(round(12/h)); ss=np.array([1.5,2.0,2.5,3.0,3.5,4.0,4.5,5.0,6.0])
    print("%6s %6s %8s %8s %8s %8s"%("fgas","rg/Rd","g(2)","g(3)","g(5)","slope"))
    for fgas in (0.15,0.30,0.50):
        for rg in (1.5,2.0,3.0):
            g=ks.Grid(N,h,3.0); rho=make_disk_gas(g,1/6,fgas,rg)
            U,info=ks.solve(g,rho,verbose=False)
            pr=profile(g,U,rho,ss); x=pr[:,2]/ss**2
            m=(ss>=2.5)&(ss<=5)
            sl=np.polyfit(np.log(x[m]),np.log(pr[:,1][m]),1)[0]
            print("%6.2f %6.1f %8.3f %8.3f %8.3f %8.4f"%(fgas,rg,pr[1,1],pr[3,1],pr[7,1],sl),flush=True)
