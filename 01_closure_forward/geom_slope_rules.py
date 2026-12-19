#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
geom_slope_rules.py — 把「外凸 1/r（视界引力）× 内凹 1/r²（本地质量）」写成可算规则
=================================================================================
几何识别（精确、无参数）：
  凸弧斜率 u_b = beta/r = sqrt(GM a0)/r   （= ZGD 几何场本身）
  凹坑斜率 u_N = GM/r^2                    （= 牛顿场）
  比值 rho = u_N/u_b = sqrt(GM/a0)/r = sqrt(x) = q
  → 作者图景里的「相对落差」变量就是 rho；总场 w = x + g sqrt(x) = rho^2 + g rho
待检规则（都保持 g_geo = g*beta/r 的 1/r 形式，只改幅度 g）：
  G1 g = sb/(1+c*rho)        斜率比线性压制
  G2 g = sb/(1+c*x)
  G3 g = sb/(1+(x/x0)^q)     无反馈（直接对 x）
  G4 g = sb/(1+c*rho)^n
  G5 闭合 g = sb/(1+(w/w0)^q), w=x+g sqrt(x)   （基线）
  G6 g = sb*exp(-c*rho)
判据（先写死）：
  J1 9 个分箱中位 rms <= 0.055
  J2 牛顿回归：太阳系土星处附加径向加速度 <= 1e-14 m/s^2
  J3 q 分组差（用逐星系 x 预测再取中位）与观测 0.104 同量级
"""
import numpy as np
from scipy.optimize import least_squares

Z0 = 64.84/70.85; SQ = np.sqrt(Z0)
A0 = 2.042625406e-10 * Z0       # 物理基准 a0_bg
BX = np.array([0.0085,0.0133,0.0205,0.0314,0.0486,0.0796,0.1425,0.2794,0.6036]) / Z0
BF = np.array([0.731,0.534,0.582,0.601,0.618,0.608,0.607,0.513,0.471]) / SQ

def g_closure(x, sb, w0, q):
    g = 0.5
    for _ in range(400):
        w = x + g*np.sqrt(x)
        gn = sb/(1+(w/w0)**q)
        if abs(gn-g) < 1e-14: return gn
        g = 0.5*(g+gn)
    return g

RULES = {
 'G1 sb/(1+c*rho)':   (lambda x,p: p[0]/(1+p[1]*np.sqrt(x)),            [0.70,1.5],  ([.2,.01],[1.2,50])),
 'G2 sb/(1+c*x)':     (lambda x,p: p[0]/(1+p[1]*x),                     [0.70,3.0],  ([.2,.01],[1.2,200])),
 'G3 sb/(1+(x/x0)^q)':(lambda x,p: p[0]/(1+(x/p[1])**p[2]),             [0.70,0.3,1.5],([.2,.005,.3],[1.2,50,6])),
 'G4 sb/(1+c*rho)^n': (lambda x,p: p[0]/(1+p[1]*np.sqrt(x))**p[2],      [0.70,1.5,1.0],([.2,.01,.2],[1.2,50,6])),
 'G6 sb*exp(-c*rho)': (lambda x,p: p[0]*np.exp(-p[1]*np.sqrt(x)),       [0.70,1.0],  ([.2,.01],[1.2,50])),
}

# 土星：g_N = 6.46e-5 m/s^2 (Saturn), x = g_N/a0
GN_SAT = 6.46e-5
X_SAT = GN_SAT/A0
DA_LIMIT = 1e-14

def saturn_extra(gfun, p):
    g = gfun(X_SAT, p)
    return g*np.sqrt(GN_SAT*A0)     # 附加径向加速度 = g*sqrt(g_N a0)

print("="*96)
print("几何识别：rho = u_N/u_b = sqrt(x) = q ；w = rho^2 + g*rho")
print("  x=0.0085 -> rho=%.3f ; x=0.0346(q=.186) -> rho=%.3f ; x=0.6036 -> rho=%.3f"
      % (np.sqrt(0.0085), 0.186, np.sqrt(0.6036)))
print("="*96)
print("%-22s %-28s %8s %12s %8s" % ("规则","参数","rms(9bin)","土星附加a","J2"))
rows={}
for name,(f,p0,bnd) in RULES.items():
    r = least_squares(lambda p: np.array([f(x,p)-y for x,y in zip(BX,BF)]), p0, bounds=bnd, max_nfev=4000)
    rms = np.sqrt(np.mean(r.fun**2)); da = saturn_extra(f, r.x)
    rows[name]=(f,r.x,rms,da)
    print("%-22s %-28s %8.4f %12.2e %8s" % (name, np.array2string(r.x,precision=3), rms, da,
          "PASS" if da<=DA_LIMIT else "FAIL"))
# 基线闭合
p5=[0.66294724,2.43377107,1.24114962]
f5=lambda x,p: g_closure(x,*p)
rms5=np.sqrt(np.mean([(f5(x,p5)-y)**2 for x,y in zip(BX,BF)]))
da5=saturn_extra(f5,p5)
rows['G5 闭合(基线)']=(f5,p5,rms5,da5)
print("%-22s %-28s %8.4f %12.2e %8s" % ('G5 闭合(基线)', np.array2string(np.array(p5),precision=3), rms5, da5,
      "PASS" if da5<=DA_LIMIT else "FAIL"))
print()
print("--- 各规则在低端的对数斜率 dln g/dln w（w≈0.1 处）与 q 分组差 ---")
# 用逐星系 x 做分组预测
import channel_decomp_v2 as cd
from collections import defaultdict
by=defaultdict(list)
for r in cd.load(): by[r[0]].append(r)
BAD6={'F563-1','F583-1','UGC00731','UGC04278','UGC05829','UGC12732'}
XS=[]
for gi,sub in by.items():
    if gi in BAD6: continue
    sub=sorted(sub,key=lambda r:r[1])[-5:]
    R=np.array([r[1] for r in sub]); Vg=np.array([r[3] for r in sub]); Vd=np.array([r[4] for r in sub]); Vb=np.array([r[5] for r in sub])
    Vb2=Vg**2+0.5*Vd**2+0.7*Vb**2; gb=Vb2*1e6/(R*3.085677581e19)
    m=gb>0
    if m.sum()<2: continue
    XS.append(np.median(gb[m]/A0))
XS=np.array(XS); lo=XS<0.01
print("观测: q>0.1 组 g=0.560, q<0.1 组 g=0.664, 差 0.104 (N_lo=%d)"%lo.sum())
for name,(f,p,rms,da) in rows.items():
    gp=np.array([f(x,p) for x in XS])
    d_lo, d_hi = np.median(gp[lo]), np.median(gp[~lo])
    # 低端斜率
    x1,x2=0.0093,0.0378
    g1,g2=f(x1,p),f(x2,p)
    w1,w2=x1+g1*np.sqrt(x1), x2+g2*np.sqrt(x2)
    slope=np.log(g2/g1)/np.log(w2/w1)
    print("%-22s 分组 %.3f/%.3f 差 %.3f ; dln g/dln w(低端)=%+.3f" % (name,d_hi,d_lo,d_lo-d_hi,slope))
print()
print("--- 要产生观测 0.104 的分组差，低端需要多陡？---")
g_hi,g_lo=0.560,0.664
x_hi,x_lo=0.0378,0.0093
w_hi=x_hi+g_hi*np.sqrt(x_hi); w_lo=x_lo+g_lo*np.sqrt(x_lo)
print("w(q>0.1)=%.4f  w(q<0.1)=%.4f  →  需要 dln g/dln w = %+.3f"
      % (w_hi,w_lo,np.log(g_lo/g_hi)/np.log(w_lo/w_hi)))
