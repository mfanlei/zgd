#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""physical_sparc_tables_2026-12-19.py — 物理基准九箱闭合表、n浮动表、六规则族与正向汇总"""
import os, numpy as np
from scipy.optimize import least_squares
Z0=64.84/70.85; SQ=np.sqrt(Z0); A0=2.042625406e-10*Z0
BX=np.array([.0085,.0133,.0205,.0314,.0486,.0796,.1425,.2794,.6036])/Z0
BF=np.array([.731,.534,.582,.601,.618,.608,.607,.513,.471])/SQ
SB=2/np.pi

def gcl(x,sb,w0,n):
    x=np.asarray(x,float); g=np.full_like(x,.5); sq=np.sqrt(np.maximum(x,0.0))
    for _ in range(1000):
        w=x+g*sq; gn=sb/(1+(w/w0)**n)
        if np.max(np.abs(gn-g))<1e-14: return gn
        g=.5*(g+gn)
    return gn

def fitN(n):
    r=least_squares(lambda p:[gcl(xx,p[0],p[1],n)-yy for xx,yy in zip(BX,BF)],[.63,2.2],bounds=([.05,.05],[1.5,50]),max_nfev=5000)
    return r.x,float(np.sqrt(np.mean(r.fun**2)))
def fit2(sb):
    r=least_squares(lambda p:[gcl(xx,sb,p[0],p[1])-yy for xx,yy in zip(BX,BF)],[1.9,1.9],bounds=([.05,.2],[50,6]),max_nfev=8000)
    return r.x,float(np.sqrt(np.mean(r.fun**2)))
def fit3():
    r=least_squares(lambda p:[gcl(xx,*p)-yy for xx,yy in zip(BX,BF)],[.663,2.43,1.24],bounds=([.05,.05,.2],[1.5,50,6]),max_nfev=8000)
    return r.x,float(np.sqrt(np.mean(r.fun**2)))
print("9-bin physical: X (phys), F_phys")
for xx,yy in zip(BX,BF): print("  %.4f %.6f"%(xx,yy))
print("fixed 2pi:",fit2(SB))
print("3p:",fit3())
print("n float:")
for n in (.3,.5,.7,1.,1.241,1.5,2.,3.):
    p,rms=fitN(n); print("  n=%.3f sb=%.6f w0=%.4f rms=%.6f deep=%.3f"%(n,p[0],p[1],rms,p[0]**2*A0*1e10))
# six rules
rho=lambda x:np.sqrt(x); xs=np.sqrt(np.array([.0085,.0133,.0205,.0314,.0486,.0796,.1425,.2794,.6036])) # paper rho values bare? use x_bare for rho labeling
rules={
'G1':(lambda x,p:p[0]/(1+p[1]*np.sqrt(x)),[.65,.5],([.05,.01],[1.5,50])),
'G2':(lambda x,p:p[0]/(1+p[1]*x),[.63,.5],([.05,.01],[1.5,200])),
'G3':(lambda x,p:p[0]/(1+(x/p[1])**p[2]),[.63,1.8,1.0],([.05,.005,.1],[1.5,50,6])),
'G4':(lambda x,p:p[0]/(1+p[1]*np.sqrt(x))**p[2],[.65,.1,2.0],([.05,.001,.1],[1.5,50,8])),
'G5':(lambda x,p:gcl(x,p[0],p[1],p[2]),[.663,2.43,1.24],([.05,.05,.2],[1.5,50,6])),
'G6':(lambda x,p:p[0]*np.exp(-p[1]*np.sqrt(x)),[.65,.3],([.05,.001],[1.5,50])),
}
print("six rules physical:")
for k,(f,p0,b) in rules.items():
    r=least_squares(lambda p:[f(xx,p)-yy for xx,yy in zip(BX,BF)],p0,bounds=b,max_nfev=8000)
    print("  %s p=%s rms=%.5f"%(k,np.array2string(r.x,precision=3),np.sqrt(np.mean(r.fun**2))))
