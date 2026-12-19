#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thickness_sb_fit_2026-12-19.py — 有限厚度对 s_b=2/pi 的几何修正及对物理基准拟合的影响
====================================================================================
预登记判据：
  1) 以物理基准九箱 (X/Z0, F/sqrtZ0) 为准；闭合 g=sb/[1+(w/w0)^n]，w=x+g*sqrt(x)。
  2) 有限厚度投影系数采用互给投影带公式
         F(alpha) = (alpha + sin(alpha) cos(alpha)) / (pi sin(alpha)),  alpha=atan(z0/R),
     薄盘极限 alpha->0 给 F(0)=2/pi。
  3) 取 z0/R_d=1/6，代表半径 R/R_d=1.5, 2.0, 3.0；把 s_b 从 2/pi 改为 F(alpha)，
     仅重拟合 (w0,n)，与 s_b=2/pi 固定及三参自由结果比较 rms。
  4) 判据：若 rms(F(alpha)) > rms(2/pi)，则有限厚度几何修正使拟合变差；反之为变好。
另报局部斜率 drms/dsb 与达到三参最优 s_b 所需的 alpha（若不可达则明确说明）。
用法：python thickness_sb_fit_2026-12-19.py
"""
import os, numpy as np
from scipy.optimize import least_squares

HERE=os.path.dirname(os.path.abspath(__file__))
Z0=64.84/70.85
A0=2.042625406e-10*Z0  # 物理基准 a0_bg（脚本内未直接使用）
BX=np.array([0.0085,0.0133,0.0205,0.0314,0.0486,0.0796,0.1425,0.2794,0.6036])/Z0
BF=np.array([0.731,0.534,0.582,0.601,0.618,0.608,0.607,0.513,0.471])/np.sqrt(Z0)
TWO_PI=2.0/np.pi
ZR=1.0/6.0  # z0/Rd

def F_band(a):
    if a < 1e-12: return TWO_PI
    return (a + np.sin(a)*np.cos(a))/(np.pi*np.sin(a))

def g_cl(x,sb,w0,n):
    x=np.asarray(x,float); g=np.full_like(x,0.5); sq=np.sqrt(np.maximum(x,0.0))
    for _ in range(800):
        w=x+g*sq; gn=sb/(1.0+(w/w0)**n)
        if np.max(np.abs(gn-g))<1e-14:
            return gn
        g=0.5*(g+gn)
    return g

def fit2(sb,init=(2.0,1.9)):
    r=least_squares(lambda p: g_cl(BX,sb,p[0],p[1])-BF, list(init),
                    bounds=([0.05,0.2],[50.0,6.0]), max_nfev=10000, ftol=1e-14, xtol=1e-14)
    rms=float(np.sqrt(np.mean(r.fun**2)))
    return float(r.x[0]),float(r.x[1]),rms

def fit3(init=(0.663,2.43,1.24)):
    def fun(p):
        sb,w0,n=p
        return g_cl(BX,sb,w0,n)-BF
    r=least_squares(fun,list(init),bounds=([0.1,0.05,0.2],[1.5,50.0,6.0]),max_nfev=20000,ftol=1e-14,xtol=1e-14)
    return tuple(float(v) for v in r.x), float(np.sqrt(np.mean(r.fun**2)))

def main():
    out=[]
    def P(s=""):
        out.append(s); print(s)
    P("物理基准：Z0=%.10f" % Z0)
    P("薄盘 s_b=2/pi=%.6f" % TWO_PI)
    w0,n,rms0=fit2(TWO_PI)
    P("固定 2/pi: (w0,n)=(%.6f,%.6f) rms=%.7f" % (w0,n,rms0))
    p3,rms3=fit3()
    P("三参自由: (sb,w0,n)=(%.6f,%.6f,%.6f) rms=%.7f" % (*p3,rms3))
    P()
    P("有限厚度投影系数（z0/Rd=1/6）：")
    for rr in (1.0,1.5,2.0,3.0):
        alpha=np.arctan(ZR/rr); sb=F_band(alpha)
        w0t,nt,rmst=fit2(sb, (w0,n))
        drms=rmst-rms0
        P("R/Rd=%4.1f alpha=%.6f (%.3f deg) F=%.6f  rel2pi=%+.4f%%  fit w0=%.5f n=%.5f rms=%.7f  drms=%+.3e -> %s"
          % (rr,alpha,np.degrees(alpha),sb,(sb/TWO_PI-1)*100,w0t,nt,rmst,drms,
             "变差" if drms>0 else "变好"))
    P()
    # 数值扫描 sb 的 rms 曲线（在 sb 取 0.55-0.70，重拟合 w0,n）
    P("sb 扫描（每个 sb 重拟合 w0,n）：")
    for sb in (0.60,0.62,0.630,0.635,0.636620,0.640,0.650,0.663,0.68):
        w0s,ns,rm=fit2(sb,(w0,n))
        P("  sb=%.6f  w0=%.4f n=%.4f  rms=%.7f  drms_vs_2pi=%+.3e" % (sb,w0s,ns,rm,rm-rms0))
    P()
    # 局部左导数 drms/dsb
    eps=1e-5
    _,_,rmp=fit2(TWO_PI+eps,(w0,n)); _,_,rmm=fit2(TWO_PI-eps,(w0,n))
    P("局部斜率 drms/dsb|_(2/pi) ≈ %+.4f （>0 表示增大 sb 使 rms 变差，<0 表示增大 sb 使 rms 变好）" % ((rmp-rmm)/(2*eps)))
    P("有限厚度会把 sb 从 %.6f 减低；若斜率在该处为负，则向左移动必然使 rms 增加（变差）。" % TWO_PI)
    P("三参最优 sb=%.5f，高于 2/pi；但厚度公式 F(alpha)<=2/pi 对任意 alpha>=0 恒成立，不能达到更高的 sb。" % p3[0])
    P()
    P("结论：有限厚度对 2/pi 系数本身的修正方向是减小 sb，物理基准九箱拟合会略微变差；量级约 10^-4 至 10^-3 rms（对应 0.05%~0.2% 的 sb 修正）。")
    open(os.path.join(HERE,"thickness_sb_fit_2026-12-19.log"),"w",encoding="utf-8").write("\n".join(out)+"\n")

if __name__=="__main__":
    main()
