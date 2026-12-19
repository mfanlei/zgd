#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ring_projection_derive.py — 按「全向响应 + 盘面环向投影」图景重推 2/pi，并做数值检验
=====================================================================================
图景（作者）：每点对整个视界球面各向同性响应；两点互给，进入配对响应的是沿连线的投影；
盘面外方向成对相消，只剩盘平面那一圈；环向均匀 ⇒ <|cos phi|> = 2/pi。

本脚本：
 A 解析：有限厚度带（半开角 alpha，立体角均匀）的 <|cos psi|> 闭式，alpha->0 与 alpha->pi/2 两端
 B 符号核查：环 vs 球；两种归一化读法（A 不归一 / B 以球归一）各自给什么
 C 数值：把 s_b 固定为 2/pi，只拟合 (w0,n)，看 rms 相对三参锚定退化多少；n 扫描
 D 传导：深端 a0^eff、宽双星 g_loc(w=.979)、球对称分支
 E delta0：常见候选对照（只报数，不当推导）
"""
import numpy as np
from scipy.optimize import least_squares

Z0 = 64.84/70.85; SQ = np.sqrt(Z0)
A0 = 2.042625406e-10 * Z0      # 物理基准 a0_bg
TWO_PI = 2.0/np.pi
BX = np.array([0.0085,0.0133,0.0205,0.0314,0.0486,0.0796,0.1425,0.2794,0.6036]) / Z0
BF = np.array([0.731,0.534,0.582,0.601,0.618,0.608,0.607,0.513,0.471]) / SQ
SB_ANCHOR, W0_ANCHOR, N_ANCHOR = 0.66294724, 2.43377107, 1.24114962

def g_closure(x, sb, w0, n):
    g = 0.5
    for _ in range(400):
        w = x + g*np.sqrt(x)
        gn = sb/(1+(w/w0)**n)
        if abs(gn-g) < 1e-14: return gn
        g = 0.5*(g+gn)
    return g

def rms(sb, w0, n):
    return float(np.sqrt(np.mean([(g_closure(x,sb,w0,n)-y)**2 for x,y in zip(BX,BF)])))

print("="*92)
print("A  有限厚度带的投影因子（解析）")
print("   方向限制在 |纬度| <= alpha 的带内、立体角均匀；配对轴在盘面内")
print("   cos psi = cos b cos phi ; dOmega = cos b db dphi")
print("   F(alpha) = [int cos^2 b db * int|cos phi|dphi] / [2pi * int cos b db]")
print("            = (alpha + sin alpha cos alpha) / (pi sin alpha)")
def F(a):
    if a < 1e-9: return TWO_PI
    return (a + np.sin(a)*np.cos(a))/(np.pi*np.sin(a))
print("   alpha->0     : %.6f   (= 2/pi = %.6f)" % (F(0), TWO_PI))
print("   alpha->pi/2  : %.6f   (= 1/2, 全天球)" % F(np.pi/2))
print()
print("   alpha[rad]  alpha[deg]   F(alpha)   相对2/pi    对应 z0/R=tan(alpha)")
for a in (0.0,0.05,0.075,0.10,0.1489,0.20,0.35,0.50,1.00,np.pi/2):
    print("   %8.4f   %8.2f    %.5f   %+7.2f%%      %.3f"
          % (a, np.degrees(a), F(a), (F(a)/TWO_PI-1)*100, np.tan(a) if a<1.5 else np.inf))
# 反解：哪个 alpha 给锚定 s_b
lo,hi=1e-4,1.5
for _ in range(200):
    mid=0.5*(lo+hi)
    if F(mid)>SB_ANCHOR: lo=mid
    else: hi=mid
a_star=0.5*(lo+hi)
print("   反解 F(alpha)=s_b(锚定 %.4f) -> alpha=%.4f rad = %.2f deg, z0/R=%.3f"
      % (SB_ANCHOR, a_star, np.degrees(a_star), np.tan(a_star)))
print("   （若 R=2Rd，则 z0/Rd=%.3f；R=3Rd 则 z0/Rd=%.3f）"
      % (2*np.tan(a_star), 3*np.tan(a_star)))

print()
print("="*92)
print("B  符号核查：环 vs 球，两种归一化")
print("   读法A（不归一）：薄环 %.4f，全天球 %.4f  -> 扁盘 < 球 ? %s"
      % (TWO_PI, 0.5, "否（环反而更大）"))
print("   读法B（以球归一，令球=1）：薄环 %.4f (=4/pi)，球 1.000 -> 扁盘 > 球（增强）" % (TWO_PI/0.5))
print("   p=3 求解器实测：球 g=1.000（严格）；盘赤道 g_eff=1.02–1.12（增强）")
print("   => 读法A 数值上落在 s_b，但与「球 g≡1」不相容（球给 0.5）")
print("      读法B 与球相容、符号与求解器一致，但给增强，不能当 s_b")

print()
print("="*92)
print("C  把 s_b 固定为 2/pi 后重拟合（自由参数从 3 降到 2）")
r3 = rms(SB_ANCHOR,W0_ANCHOR,N_ANCHOR)
print("   三参锚定 (s_b,w0,n)=(%.4f,%.4f,%.4f)  rms=%.4f" % (SB_ANCHOR,W0_ANCHOR,N_ANCHOR,r3))
res = least_squares(lambda p: [g_closure(x,TWO_PI,p[0],p[1])-y for x,y in zip(BX,BF)],
                    [2.2,1.24], bounds=([0.05,0.2],[50,6]), max_nfev=6000)
w0f,nf = res.x
r2 = rms(TWO_PI,w0f,nf)
print("   s_b=2/pi 固定，拟合 (w0,n)=(%.4f,%.4f)  rms=%.4f   (退化 %+.4f)"
      % (w0f,nf,r2,r2-r3))
print("   s_b 相对锚定：%+.2f%%" % ((TWO_PI/SB_ANCHOR-1)*100))
print()
print("   n 扫描（s_b=2/pi 固定，只拟合 w0）：")
print("     n      w0        rms      深端 s_b^2 a0 [1e-10]")
for n in (0.5,0.8,1.0,1.2412,1.5,2.0,3.0):
    rr = least_squares(lambda p: [g_closure(x,TWO_PI,p[0],n)-y for x,y in zip(BX,BF)],
                       [2.2], bounds=([0.05],[50]), max_nfev=4000)
    print("   %5.3f  %8.4f  %.4f      %.3f" % (n, rr.x[0], rms(TWO_PI,rr.x[0],n), TWO_PI**2*A0/1e-10))

print()
print("="*92)
print("D  传导到别处")
print("   深端 a0^eff = s_b^2 a0：")
print("     2/pi  : %.4f a0 = %.4f e-10" % (TWO_PI**2, TWO_PI**2*A0/1e-10))
print("     锚定  : %.4f a0 = %.4f e-10" % (SB_ANCHOR**2, SB_ANCHOR**2*A0/1e-10))
print("     相对差 %+.2f%%" % ((TWO_PI**2/SB_ANCHOR**2-1)*100))
print("   (2/pi)^2 = 4/pi^2 = %.5f  —— 「两点各贡献一次投影」自然给平方" % (TWO_PI**2))
W_WB = 0.979
g_wb_a = SB_ANCHOR/(1+(W_WB/W0_ANCHOR)**N_ANCHOR)
g_wb_b = TWO_PI/(1+(W_WB/w0f)**nf)
print("   宽双星 w=%.3f：g_loc 锚定 %.4f -> 2/pi 版 %.4f (%+.2f%%)"
      % (W_WB,g_wb_a,g_wb_b,(g_wb_b/g_wb_a-1)*100))
print("     a0^eff/a0：%.4f -> %.4f" % (g_wb_a**2,g_wb_b**2))
print("   球对称分支：g≡1 不变（壳层定理），物理基准 a0,bg=1.56 a_MOND")
print("   深端 q<0.1 样本实测 g 中位 0.694（N=5）：2/pi=%.4f，差 %+.1f%%" % (TWO_PI,(TWO_PI/0.694-1)*100))
print("   重子主导盘星系（q>0.1）实测 g 中位 0.590：2/pi=%.4f，差 %+.1f%%" % (TWO_PI,(TWO_PI/0.590-1)*100))

print()
print("="*92)
print("E  delta0 = 1 - 64.84/70.85 = %.4f 的候选对照（只报数，非推导）" % (1-64.84/70.85))
d0 = 1-64.84/70.85
cand = {'1-2/pi':1-TWO_PI,'(2/pi)^2':TWO_PI**2,'1/(2pi)':1/(2*np.pi),
        '1/12':1/12,'1/(4pi)':1/(4*np.pi),'1-4/pi^2':1-4/np.pi**2,
        '(1-2/pi)/4':(1-TWO_PI)/4,'2/pi^2':2/np.pi**2}
for k,v in cand.items():
    print("   %-14s %.4f   相对 delta0 %+7.1f%%" % (k,v,(v/d0-1)*100))
print("   => 无一由本图景导出；H 通道仍需自己的投影规则")