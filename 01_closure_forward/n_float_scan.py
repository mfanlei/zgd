#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
n_float_scan.py — 固定形状指数 n 时对 9 个分箱的闭合拟合
==========================================================
闭合：g = s_b / [1 + (w/w0)^n],  w = x + g*sqrt(x)
对每个固定 n 拟合 (s_b, w0)，报告 rms 与深端值 s_b^2 a0。
数据：SPARC 外围五点逐点池化后的 9 个 log10(x) 分箱中位（BX, BF）。

注意：本文正文表 tab:n_float 的数值由本脚本生成；早期只有日志
`n_float_scan.log`，源码由 2026-12-18 审阅补齐。固定 n=1.241 的
三参最佳行为对照，不在拟合中固定 n。

用法：python n_float_scan.py
"""
import os
import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
Z0 = 64.84/70.85; SQ = np.sqrt(Z0)
A0 = 2.042625406e-10 * Z0          # 物理基准 a0_bg
# 物理基准九箱（旧裸基准分箱按 x/Z0、F/sqrt(Z0) 换算）
BX = np.array([0.0085, 0.0133, 0.0205, 0.0314, 0.0486, 0.0796, 0.1425, 0.2794, 0.6036]) / Z0
BF = np.array([0.731, 0.534, 0.582, 0.601, 0.618, 0.608, 0.607, 0.513, 0.471]) / SQ


def g_closure(x, sb, w0, n):
    """解隐式闭合 w=x+g*sqrt(x), g=sb/(1+(w/w0)^n)。"""
    g = 0.5
    for _ in range(500):
        w = x + g * np.sqrt(x)
        gn = sb / (1.0 + (w / w0) ** n)
        if abs(gn - g) < 1e-14:
            return gn
        g = 0.5 * (g + gn)
    return g


def rms(sb, w0, n):
    return float(np.sqrt(np.mean([(g_closure(x, sb, w0, n) - y) ** 2
                                  for x, y in zip(BX, BF)])))


def main():
    lines = []
    def P(s=""):
        lines.append(s)
        print(s)

    P("n 浮动扫描（固定 n 拟合 9 箱；隐式闭合 w = x + g√x）")
    P("A0 = %.6e m/s^2" % A0)
    P("%6s %8s %8s %8s %18s" % ("n", "s_b", "w_0", "rms", "s_b^2 a0_bg [1e-10]"))
    for n in (0.3, 0.5, 0.7, 1.0, 1.241, 1.5, 2.0, 3.0):
        r = least_squares(
            lambda p: [g_closure(x, p[0], p[1], n) - y for x, y in zip(BX, BF)],
            [0.63, 2.2], bounds=([0.1, 0.05], [1.5, 50.0]), max_nfev=5000
        )
        sb, w0 = r.x
        P("%6.3f %8.3f %8.3f %8.4f %14.3f"
          % (n, sb, w0, rms(sb, w0, n), sb * sb * A0 / 1e-10))
    P()
    P("注：n≲0.23 时低端 s_b>1（g>1），物理上应排除；")
    P("    固定 n=1.241 行为三参自由最佳拟合的对照行。")
    open(os.path.join(HERE, "n_float_scan.log"), "w", encoding="utf-8").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()