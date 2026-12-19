#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wide_env_model_2026-12-18.py — 太阳邻域银河环境基线
=====================================================
目的：为“银河系环境中的宽双星”提供局部外场与潮汐张量，不引用 SPARC。
所有数值由本脚本计算；输入参数在下方注明来源。

约定
----
局部正交基：x 沿银心向外（+e_R），y 沿银河系自转方向（+e_phi），
z 指向北银极（+e_z）。加速度梯度张量定义为
    T_ij = d g_i / d x_j  （相对加速度 a_rel = T . r），
因此 T_xx > 0 为径向拉伸，T_yy < 0 为环向压缩，T_zz = -nu^2 < 0。

输入
----
R0 = 8.275 kpc, V0 = 244 km/s, 绝对加速度 pm = 5.05 uas/yr：
  Bovy (2021), arXiv:2012.02169, Table I（由 Gaia EDR3 绝对加速度换算）。
Oort 常数基线：A = 13.8, B = -15.6 km/s/kpc（Bovy 2021, Table I，±4.7）。
太阳邻域总质量密度：rho0 = 0.10 M_sun/pc^3（常用动力学值，取 ±0.02 作敏感性）。
对照 Oort 常数：A = 15.3, B = -11.9 km/s/kpc（Bovy 2017, MNRAS 468, 1382）。
a0 = Z0 c^2/R_p（共享时间—视界通道物理基准，Z0=64.84/70.85），R_p = 4.4e26 m。
"""
import numpy as np

# ---------- 常数 ----------
G = 6.67430e-11
c = 2.99792458e8
Msun = 1.98892e30
kpc = 3.085677581491367e19
pc = kpc / 1000.0
kau = 1000.0 * 1.495978707e11
yr = 365.25 * 86400.0
Rp = 4.4e26
Z0 = 64.84 / 70.85
a0 = Z0 * c * c / Rp          # 物理基准 a0_bg
LINE = "=" * 96

# ---------- 输入 ----------
R0_kpc = 8.275
V0_kms = 244.0
pm_uas_yr = 5.05
pm_err = 0.35
A21, B21, AB_err = 13.8, -15.6, 4.7
A17, B17 = 15.3, -11.9
rho0 = 0.10  # Msun/pc^3
rho_err = 0.02
z_sun_kpc = 0.020  # 太阳离银盘中面约 20 pc，仅作 g_z 小修正展示

# ---------- 单位换算 ----------
kms_kpc_to_s = 1000.0 / kpc          # (km/s/kpc) -> s^-1
kms2_kpc2_to_s2 = kms_kpc_to_s**2
msun_pc3_to_kgm3 = Msun / pc**3
mps2_to_kms_Myr = 1.0 / (1000.0 / (yr * 1e6))  # m/s^2 -> km/s/Myr

def fmt(x, n=4):
    return f"{x:.{n}e}"

out = []
def P(s=""):
    out.append(s)
    print(s)

P(LINE)
P("wide_env_model_2026-12-18.py — 太阳邻域银河环境基线")
P(LINE)

# ---------- 1. 绝对加速度 ----------
pm_rad_s = pm_uas_yr * 1e-6 * (np.pi / 180.0 / 3600.0) / yr
g_pm = c * pm_rad_s
g_pm_lo = c * (pm_uas_yr - pm_err) * 1e-6 * (np.pi / 180.0 / 3600.0) / yr
g_pm_hi = c * (pm_uas_yr + pm_err) * 1e-6 * (np.pi / 180.0 / 3600.0) / yr
g_vr = (V0_kms * 1000.0) ** 2 / (R0_kpc * kpc)
P("\n[1] 太阳处银河系加速度")
P(f"  Gaia EDR3 绝对加速度: {g_pm:.6e} m/s^2 "
  f"(±{0.5*(g_pm_hi-g_pm_lo):.2e}; 16-84 {g_pm_lo:.4e}..{g_pm_hi:.4e})")
P(f"  V0^2/R0 (V0={V0_kms:.0f} km/s, R0={R0_kpc:.3f} kpc): {g_vr:.6e} m/s^2")
P(f"  两者相对差: {abs(g_pm-g_vr)/g_pm:.4%}")
P(f"  换算为 km/s/Myr: {g_pm*mps2_to_kms_Myr:.3f}  (Bovy 2021 表值 7.34 ± 0.51)")
P(f"  x_env = g_env/a0 = {g_pm/a0:.4f}   (a0 = {a0:.6e} m/s^2)")

# ---------- 2. 潮汐张量 ----------
def tidal(A, B, rho_pc3):
    A_s = A * kms_kpc_to_s
    B_s = B * kms_kpc_to_s
    Txx = (A_s - B_s) * (3.0 * A_s + B_s)
    Tyy = -(A_s - B_s) ** 2
    fourpiGrho = 4.0 * np.pi * G * rho_pc3 * msun_pc3_to_kgm3
    Tzz = -fourpiGrho + 2.0 * (B_s**2 - A_s**2)
    return Txx, Tyy, Tzz, fourpiGrho, A_s, B_s

Txx, Tyy, Tzz, fourpiGrho, A_s, B_s = tidal(A21, B21, rho0)
tr = Txx + Tyy + Tzz
nu = np.sqrt(max(0.0, -Tzz))
nu_kms_kpc = nu / kms_kpc_to_s

P("\n[2] 局部潮汐张量（基线：Bovy 2021 Oort 常数 + rho0=0.10 Msun/pc^3）")
P("  局部基：x=银心向外 e_R, y=环向 e_phi, z=北银极 e_z")
P(f"  T_xx (径向, 拉伸)   = {Txx:+.6e} s^-2  = {Txx/kms2_kpc2_to_s2:+.1f} (km/s/kpc)^2")
P(f"  T_yy (环向, 压缩)   = {Tyy:+.6e} s^-2  = {Tyy/kms2_kpc2_to_s2:+.1f} (km/s/kpc)^2")
P(f"  T_zz (垂向, 压缩)   = {Tzz:+.6e} s^-2  = {Tzz/kms2_kpc2_to_s2:+.1f} (km/s/kpc)^2")
P(f"  迹 tr(T)            = {tr:+.6e} s^-2")
P(f"  -4*pi*G*rho0        = {-fourpiGrho:+.6e} s^-2")
P(f"  迹误差 |tr+4piGrho|/|4piGrho| = {abs(tr+fourpiGrho)/fourpiGrho:.2e}")
P(f"  垂向频率 nu = sqrt(-T_zz) = {nu:.6e} s^-1 = {nu_kms_kpc:.2f} km/s/kpc")
P(f"  Omega = A-B = {(A21-B21):.1f} km/s/kpc; 径向峰-谷 |T_xx|,|T_yy| 比较: "
  f"T_xx/|T_yy| = {abs(Txx/Tyy):.3f}")

# 对照：Bovy 2017 Oort 常数
Txx17, Tyy17, Tzz17, _, _, _ = tidal(A17, B17, rho0)
nu17 = np.sqrt(max(0.0, -Tzz17)) / kms_kpc_to_s
P("\n[2b] 对照：Bovy 2017 Oort 常数 (A=15.3, B=-11.9)")
P(f"  T_xx = {Txx17:+.6e} s^-2, T_yy = {Tyy17:+.6e} s^-2, "
  f"T_zz = {Tzz17:+.6e} s^-2, nu = {nu17:.2f} km/s/kpc")

# ---------- 3. 潮汐与双星内部加速度比较 ----------
Mbin = 2.0 * Msun
Tmax = np.max(np.abs(np.array([Txx, Tyy, Tzz])))
s_tide = (G * Mbin / Tmax) ** (1.0 / 3.0)
P("\n[3] 潮汐 vs 内部引力（M=2 Msun）")
P(f"  max|T_ij| = {Tmax:.3e} s^-2;  T_max*s = Gm/s^2 的尺度 s_tide = "
  f"{s_tide/kau:.1f} kau = {s_tide/kpc:.4f} kpc")
P("  s[kau]     g_int[m/s^2]    Tmax*s[m/s^2]    ratio      deltaE/E_env")
for s_kau in (2.0, 10.0, 20.0, 30.0, 60.0, 100.0, 300.0):
    s = s_kau * kau
    g_int = G * Mbin / s**2
    a_tide = Tmax * s
    P(f"  {s_kau:7.1f}  {g_int:12.3e}  {a_tide:14.3e}  {a_tide/g_int:10.3e}  {a_tide/g_pm:11.3e}")

# ---------- 4. 不确定度传播（独立高斯，仅作量级显示） ----------
rng = np.random.default_rng(20261218)
n = 20000
pm_s = rng.normal(pm_uas_yr, pm_err, n)
g_s = c * np.maximum(pm_s, 0.1) * 1e-6 * (np.pi / 180.0 / 3600.0) / yr
A_samp = rng.normal(A21, AB_err, n)
B_samp = rng.normal(B21, AB_err, n)
rho_samp = np.maximum(rng.normal(rho0, rho_err, n), 0.0)
Txx_s, Tyy_s, Tzz_s, _, _, _ = tidal(A_samp, B_samp, rho_samp)
nu_s = np.sqrt(np.maximum(0.0, -Tzz_s)) / kms_kpc_to_s
x_s = g_s / a0
def q16_84(x):
    return np.percentile(x, [16, 50, 84])
P("\n[4] 不确定度（独立高斯抽样 20000 次；仅示量级，不当作严格似然）")
for name, arr in [("g_env [1e-10 m/s^2]", g_s / 1e-10),
                  ("x_env", x_s),
                  ("T_xx [1e-30 s^-2]", Txx_s / 1e-30),
                  ("T_yy [1e-30 s^-2]", Tyy_s / 1e-30),
                  ("T_zz [1e-30 s^-2]", Tzz_s / 1e-30),
                  ("nu [km/s/kpc]", nu_s)]:
    lo, med, hi = q16_84(arr)
    P(f"  {name:22s}: {med:9.3f}  (16-84: {lo:9.3f} .. {hi:9.3f})")

# ---------- 5. 太阳离盘中面小修正 ----------
g_z = -nu**2 * (z_sun_kpc * kpc)
P("\n[5] 太阳离银盘中面 z=20 pc 的垂向加速度（轴对称近似）")
P(f"  g_z = -nu^2 z = {g_z:.3e} m/s^2,  |g_z|/g_env = {abs(g_z)/g_pm:.4f}")
P(f"  注：该小项只改变 g_env 方向约 {np.degrees(np.arctan(abs(g_z)/g_pm)):.3f} deg；"
  "主分析可先取 z=0。")

# ---------- 6. 判据 ----------
P("\n[6] 预登记自检")
ok1 = abs(g_pm - g_vr) / g_pm < 0.05
ok2 = abs(tr + fourpiGrho) / fourpiGrho < 1e-10
ok3 = 60.0 < nu_kms_kpc < 90.0
ratio20 = (Tmax * 20.0 * kau) / (G * Mbin / (20.0 * kau) ** 2)
ok4 = ratio20 < 1e-2
P(f"  K1 |g_pm - V0^2/R0|/g_pm < 5%          : {ok1}  ({abs(g_pm-g_vr)/g_pm:.4%})")
P(f"  K2 |tr(T)+4piGrho|/(4piGrho) < 1e-10   : {ok2}  ({abs(tr+fourpiGrho)/fourpiGrho:.2e})")
P(f"  K3 60 < nu < 90 km/s/kpc               : {ok3}  ({nu_kms_kpc:.2f})")
P(f"  K4 潮汐/内部引力 at 20 kau < 1e-2      : {ok4}  ({ratio20:.3e})")

# ---------- 7. 旧标量外推在更新环境后的对照（仅作基准，不代表取向模型） ----------
sb = 2.0 / np.pi
w0, nn = 1.88984227, 1.95016037   # 物理基准九箱、s_b=2/pi 锚定
P("\n[7] 简化标量闭合外推（物理基准）：环境场强从 2.0e-10 更新到 Gaia 总场的对照")
P("    仅作简化标量对照；不能代替取向/潮汐双体解。")
P("    E_env[1e-10]   w_inf    g_loc     lam[kau]   gamma_inf")
for E in (2.0e-10, g_pm):
    w = E / a0
    gloc = sb / (1.0 + (w / w0) ** nn)
    lam = np.sqrt(G * a0 * Mbin) / E * gloc
    ginf = 1.0 + (np.pi / 4.0) * gloc**2 * (a0 / E)
    P(f"    {E/1e-10:8.4f}   {w:7.4f}  {gloc:7.4f}   {lam/kau:8.3f}   {ginf:8.4f}")

P(LINE)

open(__file__.replace(".py", ".log"), "w").write("\n".join(out) + "\n")