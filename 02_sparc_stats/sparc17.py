#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""full175_stats_physical.py — 物理基准、全部175星系的外围(最多)5点统计
说明：4个星系(D512-2, NGC6789, UGC00634, UGC07232)只有4个径向点，使用其全部4点。
对每个星系在外围点上取中位数，再对175个星系取中位数/IQR。
"""
import numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
from scipy.stats import mannwhitneyu
# Table1 props
t1={}
for ln in open(os.path.join(HERE,'SPARC_Table1_Lelli2016.mrt'),encoding='utf-8',errors='ignore'):
    tk=ln.split()
    if len(tk)<18: continue
    try: t1[tk[0]]=dict(T=float(tk[1]),Inc=float(tk[5]),SBdisk=float(tk[12]),Vflat=float(tk[15]))
    except: pass
G=6.67430e-11; KPC=3.0856775814913673e19; KM=1000.0
Z0=64.84/70.85; A0=2.042625406e-10*Z0
MLD,MLB=0.5,0.7
rows={}
for ln in open(os.path.join(HERE,'MassModels_Lelli2016c.mrt.txt'),encoding='utf-8',errors='ignore'):
    if len(ln)<60 or not ln[12:18].strip(): continue
    try: r=(float(ln[19:25]),float(ln[26:32]),float(ln[39:45]),float(ln[46:52]),float(ln[53:59]))
    except: continue
    rows.setdefault(ln[0:11].strip(),[]).append(r)
eta=[]; gg=[]; qq=[]; names=[]
for gi,rs in rows.items():
    rs=sorted(rs,key=lambda x:x[0])
    R=np.array([r[0] for r in rs]); Vo=np.array([r[1] for r in rs]); Vg=np.array([r[2] for r in rs]); Vd=np.array([r[3] for r in rs]); Vb=np.array([r[4] for r in rs])
    Vb2=Vg**2+MLD*Vd**2+MLB*Vb**2
    ok=(R>0)&(Vo>0)&(Vb2>0)
    if ok.sum()<1: continue
    # 外围最多5点
    idx=np.where(ok)[0]
    idx=idx[np.argsort(R[idx])][-5:]
    Rk=R[idx]; Vok=Vo[idx]; Vbk=Vb2[idx]
    # 点质量上确界：用最外点的包围质量作为总质量代理
    Mtot=R[np.where(ok)[0]][-1]*KPC*(Vb2[np.where(ok)[0]][-1]*KM**2)/G
    Vgeo_pt2=np.sqrt(G*Mtot*A0)
    eta_g=np.median((Vok**2-Vbk)*KM**2/Vgeo_pt2)
    Vgeo2=np.sqrt(Rk*KPC*Vbk*KM**2*A0)
    g_g=np.median((Vok**2-Vbk)*KM**2/Vgeo2)
    q_g=np.median(Vbk*KM**2*Rk*KPC/(Rk*KPC)**2) # placeholder
    q_g=np.median(Vbk*KM**2/(Rk*KPC*A0))**0.5
    eta.append(eta_g); gg.append(g_g); qq.append(q_g); names.append(gi)
eta=np.array(eta); gg=np.array(gg); qq=np.array(qq)
print('N galaxies:',len(eta))
print('eta median %.4f violations eta>1: %d/%d'%(np.median(eta),(eta>1).sum(),len(eta)))
print('g median %.4f IQR [%.4f,%.4f] max %.4f'%(np.median(gg),*np.percentile(gg,[25,75]),gg.max()))
print('q median %.4f'%np.median(qq))
hi=qq>=0.1
print('q>=0.1 N=%d med g=%.4f; q<0.1 N=%d med g=%.4f diff %.4f'%(hi.sum(),np.median(gg[hi]),(~hi).sum(),np.median(gg[~hi]),np.median(gg[~hi])-np.median(gg[hi])))
u,p=mannwhitneyu(gg[~hi],gg[hi],alternative='two-sided'); print('Mann-Whitney p=%.4f'%p)
print('g>1: %d/%d = %.2f%%'%((gg>1).sum(),len(gg),100*(gg>1).mean()))
# 属性对比
import numpy as _np
mask=gg>1
for lab,arr in [('Inc',[t1.get(k,{}).get('Inc',_np.nan) for k in names]),('HubbleT',[t1.get(k,{}).get('T',_np.nan) for k in names]),('SBdisk',[t1.get(k,{}).get('SBdisk',_np.nan) for k in names]),('Vflat',[t1.get(k,{}).get('Vflat',_np.nan) for k in names]),('q',qq),('x',qq**2)]:
    a=_np.array(arr,float); ok=_np.isfinite(a)
    u,pv=mannwhitneyu(a[ok&mask],a[ok&(~mask)],alternative='two-sided')
    print('g>1 vs rest %-8s med %.3f vs %.3f p=%.4f'%(lab,_np.median(a[ok&mask]),_np.median(a[ok&(~mask)]),pv))
