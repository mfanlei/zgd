#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
solar_system_constraint_2026-12-19.py — 层级重整化下太阳系土星约束
====================================================================
口径：
  Z0 = 64.84/70.85, a0bg = Z0*a0
  银河系局域（R0=8.275 kpc）物理基准：x=0.6892, g=0.47568, a0geom=g^2*a0bg
  太阳系内部球对称自响应 g_self=1；外部环境取局域 a0geom。
  土星 g_N=6.458e-5 m/s^2，几何项 sqrt(gN*a0geom)；
  f_trunc=0.5/x^p 上限取附加加速度 <=1e-14 m/s^2。
用法：python solar_system_constraint_2026-12-19.py
"""
import os, math
HERE=os.path.dirname(os.path.abspath(__file__))
A0=2.042625406e-10
Z0=64.84/70.85
A0BG=Z0*A0
G_LOCAL=0.47568
A0GEOM=4.229837e-11
GN_SAT=6.458e-5
BOUND=1e-14

def bound(g, a0geom, gn=GN_SAT, lim=BOUND):
    x=gn/a0geom
    geo=math.sqrt(gn*a0geom)
    fbase=0.5/x
    add=fbase*geo
    fmax=lim/geo
    pmin=(math.log(0.5)-math.log(fmax))/math.log(x)
    return x,geo,fbase,add,fmax,pmin

def main():
    out=[]
    def P(s=""):
        out.append(s); print(s)
    P("Z0=%.10f  a0bg=%.6e  a0=%.6e" % (Z0,A0BG,A0))
    P("局域标度 a0geom=%.6e (g=%.5f, x_local=0.6887--0.6892)" % (A0GEOM,G_LOCAL))
    # fixed correct x_local from 0.6892
    P("局域 x=0.6892；校验 g^2*a0bg=%.6e" % (G_LOCAL**2*A0BG))
    x,geo,fb,add,fmax,pmin=bound(G_LOCAL,A0GEOM)
    P("新层级物理基准：x_sat=%.6e geo=%.6e f_base=%.6e add=%.6e add/1e-14=%.3f p_min=%.6f"
      % (x,geo,fb,add,add/BOUND,pmin))
    # 旧口径引用
    xo=3.162e5; geoo=1.149e-7
    fbo=0.5/xo; addo=fbo*geoo
    fo=BOUND/geoo; pmino=(math.log(0.5)-math.log(fo))/math.log(xo)
    P("旧裸口径：x=%.4e geo=%.4e f_base=%.4e add=%.4e add/1e-14=%.1f p_min=%.4f"
      % (xo,geoo,fbo,addo,addo/BOUND,pmino))
    P()
    P("方向包络（仅示系统项量级）：若环境 g 相对代表值变化 +-10%%，a0geom 变化 +-20%%：")
    for fac in (0.9,1.0,1.1):
        g=G_LOCAL*fac; ag=g*g*A0BG
        xx,gg,ff,aa,fm,pm=bound(g,ag)
        P("  g*%.1f=%.5f a0geom=%.4e x=%.4e add=%.3e (%.2fx) pmin=%.4f"
          % (fac,g,ag,xx,aa,aa/BOUND,pm))
    P("注：方向性来自扁盘的赤道/极轴各向异性；此处只用整体比例的包络示意，不把三维椭球增强因子与2/pi层直接相乘。")
    open(os.path.join(HERE,"solar_system_constraint_2026-12-19.log"),"w",encoding="utf-8").write("\n".join(out)+"\n")
if __name__=="__main__": main()
