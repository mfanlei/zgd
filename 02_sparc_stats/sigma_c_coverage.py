#!/usr/bin/env python3
"""
Σ_c 覆盖度检验最终版
=========================================================
- 输出：终端打印所有关键统计量（回归、残差分析、置信区间）
- 输出：sigma_c_test_final.png（单幅右图，300 dpi，可直接入论文）
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import os

# ==================== 常量 ====================
G = 6.67430e-11
KPC = 3.085677581e19
KM = 1000.0
Msun = 1.989e30
pc = 3.086e16
Z0 = 64.84/70.85
a0 = 2.042625406e-10 * Z0  # 物理基准 a0_bg=Z0 a0

Sigma_c = a0 / (np.pi * G) / Msun * pc**2
print(f"Sigma_c 理论值 = {Sigma_c:.1f} Msun/pc^2")

GAS_HE_FACTOR = 1.0
ML_DISK, ML_BUL = 0.5, 0.7

# ==================== 读旋转曲线 ====================
HERE = os.path.dirname(os.path.abspath(__file__))
rot_file = os.path.join(HERE,'MassModels_Lelli2016c.mrt.txt')
DF = pd.read_csv(rot_file, sep=r'\s+', skiprows=25, header=None,
                 names=['ID','D','R','Vobs','e_Vobs','Vgas','Vdisk','Vbul','SBdisk','SBbul'])
DF = DF.dropna(subset=['ID'])

DF['Vbar'] = np.sqrt(GAS_HE_FACTOR*DF['Vgas']**2
                     + ML_DISK*DF['Vdisk']**2
                     + ML_BUL*DF['Vbul']**2)
last = DF.sort_values(['ID','R']).groupby('ID', as_index=False).last()

# ==================== 读 Table1 (自动定位起点) ====================
t1_file = os.path.join(HERE,'SPARC_Table1_Lelli2016.mrt')
with open(t1_file, 'r') as f:
    lines = f.readlines()
skip_count = next(i for i, line in enumerate(lines) if line.strip().startswith('CamB'))

t1 = pd.read_csv(t1_file, sep=r'\s+', skiprows=skip_count, header=None,
                 names=['Galaxy','T','D','e_D','f_D','Inc','e_Inc','L36','e_L36',
                        'Reff','SBeff','Rdisk','SBdisk_t1','MHI','RHI',
                        'Vflat','e_Vflat','Q','Ref'])
t1 = t1.dropna(subset=['Galaxy'])

# 计算需要的量
R_last = last['R'].values
Vbar_last = last['Vbar'].values
R_m = R_last * KPC
Vb_ms = Vbar_last * KM
M_dyn = Vb_ms**2 * R_m / G
Sigma_dyn = M_dyn / (np.pi * R_m**2) / Msun * pc**2
q = Vb_ms / np.sqrt(R_m * a0)

# ==================== 合并 Table1 ====================
t1_merge = t1[['Galaxy', 'Rdisk', 'SBdisk_t1']].rename(
    columns={'Galaxy':'ID', 'SBdisk_t1':'SBdisk_table1'}
)
last_merged = last.merge(t1_merge, on='ID', how='left')

Rdisk = last_merged['Rdisk'].values
SBdisk_t1 = last_merged['SBdisk_table1'].values

# 光度量（指数盘累积平均面密度）
x = R_last / Rdisk
gamma_x = 1.0 - (1.0 + x) * np.exp(-x)
Sigma0 = SBdisk_t1 * ML_DISK
Sigma_light_mean = np.where(x > 0.01, 
                            (2.0 * Sigma0 / x**2) * gamma_x, 
                            Sigma0)

mask = (np.isfinite(q) & np.isfinite(Sigma_light_mean) & np.isfinite(Sigma_dyn)
        & (Sigma_light_mean > 0) & (Sigma_dyn > 0) & (q > 0) & (Rdisk > 0))

q_m = q[mask]
S_light = Sigma_light_mean[mask]
S_dyn = Sigma_dyn[mask]
log_q = np.log10(q_m)
log_S_light = np.log10(S_light)

# ==================== 主回归 ====================
slope, intercept, r_val, p_val, std_err = stats.linregress(log_S_light, log_q)
intercept_fixed = np.mean(log_q - 0.5*log_S_light)
Sigma_c_fit = 10**(-2*intercept_fixed)

print(f"\n有效星系 = {mask.sum()} / {len(last)}")
print("\n" + "="*65)
print("独立检验：q vs 包围平均面密度 Σ_light(<R_last)")
print("="*65)
print(f"自由回归：斜率 = {slope:.3f} ± {std_err:.3f} (理论 0.5)")
print(f"          R² = {r_val**2:.3f}, p = {p_val:.2e}")
print(f"强制斜率=0.5：反推 Σ_c = {Sigma_c_fit:.1f} (理论 {Sigma_c:.1f})")

# ==================== 残差分析 ====================
resid = np.log10(q_m) - 0.5*np.log10(S_light)
t1b = t1[['Galaxy','D','L36','Vflat','MHI']].rename(columns={'Galaxy':'ID','D':'D_t1'})
g = last_merged[mask].merge(t1b, on='ID', how='left')

den = GAS_HE_FACTOR*g['Vgas'].values**2 + ML_DISK*g['Vdisk'].values**2 + ML_BUL*g['Vbul'].values**2
fgas = GAS_HE_FACTOR*g['Vgas'].values**2 / den
fbul = ML_BUL*g['Vbul'].values**2 / den
lgas = np.log10(g['MHI'].values / g['L36'].values)

print("\n" + "="*65)
print("残差分析（验证斜率缺失来源）")
print("="*65)
for name, x in [('fgas(R_last)', fgas), ('fbul(R_last)', fbul), ('log(M_HI/L36)', lgas)]:
    ok = np.isfinite(x)
    sl, ic, r, p, se = stats.linregress(x[ok], resid[ok])
    print(f"resid ~ {name:14s}: slope={sl:+.3f}±{se:.3f}  r={r:+.3f}  p={p:.2e}  N={ok.sum()}")

N = len(resid); rng = np.random.default_rng(1); bs = []
for _ in range(2000):
    i = rng.integers(0, N, N); bs.append(10**(-2*np.mean(resid[i])))
print(f"\nSigma_c,fit = {10**(-2*resid.mean()):.1f}  95% CI [{np.percentile(bs,2.5):.0f}, {np.percentile(bs,97.5):.0f}]")

# ==================== 画图（修复LaTeX渲染问题） ====================
plt.rcParams.update({'axes.unicode_minus': False, 'font.size': 12})
fig, ax = plt.subplots(figsize=(7, 5.5))

ax.scatter(log_S_light, log_q, s=25, alpha=0.6, edgecolors='k', linewidth=0.3, label='SPARC galaxies')
x_fit = np.linspace(log_S_light.min(), log_S_light.max(), 100)
ax.plot(x_fit, slope*x_fit + intercept, 'r-', lw=2, 
        label=f'Fit slope = {slope:.2f} ± {std_err:.2f}')
ax.plot(x_fit, 0.5*x_fit - 0.5*np.log10(Sigma_c), 'k--', lw=1.5, 
        label=f'Theory ($\Sigma_c$ = {Sigma_c:.0f})')

# 改用简单的文本标签，避免 Matplotlib 渲染失败
ax.set_xlabel('log10( Mean $\\Sigma_{light}$(<R$_{last}$) [M$_\odot$/pc$^2$] )')
ax.set_ylabel('log10( q )')
ax.set_title('Stellar Disk Coverage of Baryonic Surface Density')
ax.legend(loc='lower right', frameon=True)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(HERE,'sigma_c_test_final.png'), dpi=300)
print("\n图已保存: sigma_c_test_final.png (单幅右图, 300 dpi, 已修复标签)")

# ==================== V1: 自检与分箱覆盖率 ====================
print("\n" + "="*65)
print("V1 验证：数据对齐与分箱覆盖率")
print("="*65)
print("MF head:\n", DF[['ID','R','Vobs','Vgas','Vdisk','Vbul']].head(3).to_string())
print("last head:\n", last[['ID','R','Vobs','Vbar']].head(3).to_string())
print("D 对齐 max|D-D_t1| =", np.nanmax(np.abs(g['D']-g['D_t1'])))
print("Vflat 中位差 =", np.nanmedian(np.abs(g['Vobs']-g['Vflat'])))
print("行数/星系数:", len(DF), DF['ID'].nunique())

for lab, m in [('low logS<0.5', log_S_light<0.5), ('high logS>1.5', log_S_light>1.5)]:
    print(f"{lab}: N={int(m.sum())} geo<S_light/S_dyn>={10**np.mean(np.log10(S_light[m]/S_dyn[m])):.2f}")

# ==================== V2: 质光比敏感性 ====================
# ==================== V2 修正版（自包含）====================
print("\n" + "="*65)
print("V2 修正版：质光比敏感性（Υ=0.5 基线必须复现 0.245 / 332.2）")
print("="*65)
_KM, _KPC, _PC, _G, _MSUN = 1e3, 3.0857e19, 3.0857e16, 6.674e-11, 1.989e30
_Sc = a0/(np.pi*_G)*_PC**2/_MSUN
print(f"Σ_c（由 a0 自算）= {_Sc:.1f}  (主脚本 465.8)")
t1c = pd.read_csv(t1_file, sep=r'\s+', skiprows=skip_count, header=None,
        names=['Galaxy','T','D','e_D','f_D','Inc','e_Inc','L36','e_L36','Reff','SBeff',
               'Rdisk','SBdisk_t1','MHI','RHI','Vflat','e_Vflat','Q','Ref'])
t1c = t1c.dropna(subset=['Galaxy'])[['Galaxy','Rdisk','SBdisk_t1']].rename(
        columns={'Galaxy':'ID','Rdisk':'Rd_T1','SBdisk_t1':'SB_T1'})
v2 = g.merge(t1c, on='ID', how='left')                       # 按 ID 合并，不依赖行序
v2 = v2[np.isfinite(v2['Rd_T1']) & (v2['Rd_T1']>0) & (v2['SB_T1']>0)].reset_index(drop=True)
print(f"N = {len(v2)}  (应 175)")
_R  = v2['R'].values
_x  = _R/v2['Rd_T1'].values
_gam = 1-(1+_x)*np.exp(-_x)
for _ML in (0.5, 0.7):
    _Vb = np.sqrt(GAS_HE_FACTOR*v2['Vgas'].values**2 + _ML*v2['Vdisk'].values**2 + ML_BUL*v2['Vbul'].values**2)
    _q  = _Vb*_KM/np.sqrt(_R*_KPC*a0)                        # q² = Vbar²/(R·a0) = Σ_dyn/Σ_c
    _Sl = _ML*np.where(_x>0.01, 2*v2['SB_T1'].values*_gam/_x**2, v2['SB_T1'].values)
    _lq, _lS = np.log10(_q), np.log10(_Sl)
    _sl, _ic, _r, _p, _se = stats.linregress(_lS, _lq)
    _Scf = 10**(-2*np.mean(_lq - 0.5*_lS))
    print(f"ML_DISK={_ML}: 斜率 = {_sl:.3f}±{_se:.3f}   Σ_c,fit = {_Scf:.1f}")
    if _ML == 0.5:
        print(f"  Vbar 复现 max|ΔVbar| = {np.max(np.abs(_Vb - v2['Vbar'].values)):.2e}  (应≈0)")
