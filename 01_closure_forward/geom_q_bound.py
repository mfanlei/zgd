#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在「9分箱 rms<=0.055」+「土星附加 a<=1e-14」双约束下，q 分组差最大能到多少？"""
import numpy as np
from scipy.optimize import least_squares
from collections import defaultdict
import channel_decomp_v2 as cd
Z0=64.84/70.85; SQ=np.sqrt(Z0)
A0=2.042625406e-10*Z0; GN_SAT=6.46e-5; XSAT=GN_SAT/A0; LIM=1e-14
BX=np.array([0.0085,0.0133,0.0205,0.0314,0.0486,0.0796,0.1425,0.2794,0.6036])/Z0
BF=np.array([0.731,0.534,0.582,0.601,0.618,0.608,0.607,0.513,0.471])/SQ
by=defaultdict(list)
for r in cd.load(): by[r[0]].append(r)
BAD6={'F563-1','F583-1','UGC00731','UGC04278','UGC05829','UGC12732'}
XS=[]
for gi,sub in by.items():
    if gi in BAD6: continue
    sub=sorted(sub,key=lambda r:r[1])[-5:]
    R=np.array([r[1] for r in sub]); Vg=np.array([r[3] for r in sub]); Vd=np.array([r[4] for r in sub]); Vb=np.array([r[5] for r in sub])
    Vb2=Vg**2+0.5*Vd**2+0.7*Vb**2; gb=Vb2*1e6/(R*3.085677581e19); m=gb>0
    if m.sum()<2: continue
    XS.append(np.median(gb[m]/A0))
XS=np.array(XS); lo=XS<0.1
def gc(x,sb,w0,q):
    g=.5
    for _ in range(300):
        w=x+g*np.sqrt(x); gn=sb/(1+(w/w0)**q)
        if abs(gn-g)<1e-13: return gn
        g=.5*(g+gn)
    return g
def metrics(p):
    rms=np.sqrt(np.mean([(gc(x,*p)-y)**2 for x,y in zip(BX,BF)]))
    da=gc(XSAT,*p)*np.sqrt(GN_SAT*A0)
    gp=np.array([gc(x,*p) for x in XS])
    return rms,da,np.median(gp[lo])-np.median(gp[~lo])
print("%6s %8s %8s %10s %12s %8s"%("q","sb","w0","rms_bin","土星a","分组差"))
best=0
for q in [0.8,1.0,1.2,1.3,1.5,2.0,2.5,3.0]:
    r=least_squares(lambda p:[gc(x,p[0],p[1],q)-y for x,y in zip(BX,BF)],[0.66,2.0],
                    bounds=([.3,.05],[1.2,50]),max_nfev=2000)
    p=(r.x[0],r.x[1],q); rms,da,dg=metrics(p)
    ok = (rms<=0.055) and (da<=LIM)
    if ok: best=max(best,dg)
    print("%6.2f %8.3f %8.3f %10.4f %12.2e %8.3f %s"%(q,p[0],p[1],rms,da,dg,"OK" if ok else ("rms×" if rms>0.055 else "土星×")))
print("\n双约束下可达的最大 q 分组差 = %.3f （观测 0.104）"%best)
