#!/usr/bin/env python3
"""
方向二：RAR 形状拟合与 f_trunc 反演（最终版）
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit, minimize_scalar
import warnings
warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))

# ==================== 常量与数据 ====================
G, KPC, KM = 6.67430e-11, 3.085677581e19, 1000.0
Z0 = 64.84/70.85
a0_ZGD = 2.042625406e-10 * Z0  # 物理基准 a0_bg=Z0 a0
GAS_HE_FACTOR, ML_DISK, ML_BUL = 1.0, 0.5, 0.7

DF = pd.read_csv(os.path.join(HERE, 'MassModels_Lelli2016c.mrt.txt'), sep=r'\s+', skiprows=25, header=None,
                 names=['ID','D','R','Vobs','e_Vobs','Vgas','Vdisk','Vbul','SBdisk','SBbul'])
DF = DF.dropna(subset=['ID'])
DF['Vbar'] = np.sqrt(GAS_HE_FACTOR*DF['Vgas']**2 + ML_DISK*DF['Vdisk']**2 + ML_BUL*DF['Vbul']**2)
DF['R_m'] = DF['R'] * KPC
DF['g_obs'] = (DF['Vobs'] * KM)**2 / DF['R_m']
DF['g_bar'] = (DF['Vbar'] * KM)**2 / DF['R_m']

data = DF[(DF['g_obs'] > 0) & (DF['g_bar'] > 0)].copy()
data['x'] = data['g_bar'] / a0_ZGD
data['nu_obs'] = data['g_obs'] / data['g_bar']

# ==================== 拟合 ====================
def nu_ZGD(x, g): return 1.0 + g / np.sqrt(x)
def nu_MOND_fix(x): return 0.5 + np.sqrt(0.25 + 1.20e-10 / (x * a0_ZGD))

popt_zgd, _ = curve_fit(nu_ZGD, data['x'], data['nu_obs'], p0=[0.6], bounds=(0, 2))
g_fit = popt_zgd[0]
aM_fit = 1.20e-10

# 对数空间拟合
g_log = minimize_scalar(lambda g: np.sum((np.log10(data['nu_obs']) - np.log10(1 + g/np.sqrt(data['x'])))**2), bounds=(0.3, 1.2), method='bounded').x

# ==================== 预登记判定与统计量输出 ====================
xv, nv, idv = data['x'].values, data['nu_obs'].values, data['ID'].values
def f_trunc_paper(x):
    lx = np.log10(np.clip(x, 1e-30, None)); f = np.ones_like(lx)
    m = x > 0.2
    # 假设你的锚点插值是在 log-log 空间
    f[m] = 10**np.interp(lx[m], np.log10([0.2, 1, 5, 1e5]), np.log10([1, 0.5, 0.1, 1e-5]))
    return f

nu_bare = 1 + g_fit/np.sqrt(xv)
nu_full = 1 + f_trunc_paper(xv)*g_fit/np.sqrt(xv)

print("g_fit_linear=%.4f g_fit_log=%.4f aM_fit=%.4e"%(g_fit,g_log,aM_fit))
import numpy as _np
xg=_np.logspace(-2,1,300)
d=_np.log10(1+g_fit/_np.sqrt(xg))-_np.log10(0.5+_np.sqrt(0.25+1.2e-10/(xg*a0_ZGD)))
for lo,hi in [(-2,3),(np.log10(0.03),np.log10(3))]:
 m=(_np.log10(xg)>=lo)&(_np.log10(xg)<=hi); print("diff range logx[%.2f,%.2f] max abs=%.3f dex"%(_np.log10(xg[m])[0],_np.log10(xg[m])[-1],abs(d[m]).max()))
print("diff at x=1: %.3f dex"%d[_np.argmin(abs(xg-1))])
print("\n" + "="*60)
print("预登记判定：裸模型 vs 截断模型的高端残差")
print("="*60)
for lab, m in [('x>3', xv > 3), ('x>10', xv > 10)]:
    for name, nm in [('untruncated', nu_bare), ('full', nu_full)]:
        r = np.log10(nv[m]/nm[m]); ng = len(np.unique(idv[m]))
        print(f"[{name}] {lab:5s} N={m.sum():4d} Ng={ng:3d} med={np.median(r):+.3f} mean={r.mean():+.3f} sc={r.std(ddof=1):.3f} z_gal={r.mean()/(r.std(ddof=1)/np.sqrt(ng)):+.1f}")

# ==================== 图1：RAR与残差 ====================
x_grid = np.logspace(-3, 3, 200)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
ax = axes[0]
ax.scatter(np.log10(data['x']), np.log10(data['nu_obs']), s=2, alpha=0.1, color='gray')
ax.plot(np.log10(x_grid), np.log10(nu_ZGD(x_grid, g_fit)), 'r-', lw=2, label=f'ZGD (g={g_fit:.2f})')
ax.plot(np.log10(x_grid), np.log10(nu_MOND_fix(x_grid)), 'k--', lw=2, label=r'MOND ($a_M$=1.20$\times10^{-10}$)')
ax.set_xlabel(r'$\log_{10}(g_{\rm bar}/a_{0,\mathrm{bg}})$'); ax.set_ylabel('log10( nu = g_obs / g_bar )')
ax.set_title('Radial Acceleration Relation'); ax.legend(); ax.grid(alpha=0.3)

data['resid'] = np.log10(data['nu_obs']) - np.log10(nu_ZGD(data['x'], g_fit))
bins = np.linspace(-3, 3, 30)
data['bin'] = pd.cut(np.log10(data['x']), bins)
bin_centers = data.groupby('bin', observed=True)['x'].apply(lambda s: np.log10(s).mean())
bin_resids = data.groupby('bin', observed=True)['resid'].median()
ax = axes[1]
ax.plot(bin_centers, bin_resids, 'ro-', lw=1.5); ax.axhline(0, color='k', linestyle='--')
ax.set_xlabel(r'$\log_{10}(g_{\rm bar}/a_{0,\mathrm{bg}})$'); ax.set_ylabel('log10( nu_obs ) - log10( nu_ZGD )')
ax.set_title('ZGD Model Residuals'); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'direction2_rar_fit.png'), dpi=300)

# ==================== 图2：反演 f_trunc（修正误差棒） ====================
data['nu_zgd_bare'] = nu_ZGD(data['x'], g_fit)
data['f_trunc_obs'] = (data['nu_obs'] - 1.0) / (data['nu_zgd_bare'] - 1.0)
mask_trunc = (data['x'] > 0.01) & (data['x'] < 50) & np.isfinite(data['f_trunc_obs'])
df_trunc = data[mask_trunc].copy()
df_trunc['bin'] = pd.cut(df_trunc['x'], np.logspace(-2, 2, 20))

bin_centers = df_trunc.groupby('bin', observed=True)['x'].median()
bin_ftrunc = df_trunc.groupby('bin', observed=True)['f_trunc_obs'].median()
q16 = df_trunc.groupby('bin', observed=True)['f_trunc_obs'].quantile(0.16).reindex(bin_ftrunc.index)
q84 = df_trunc.groupby('bin', observed=True)['f_trunc_obs'].quantile(0.84).reindex(bin_ftrunc.index)

# ==================== 图2：反演 f_trunc（修正误差棒） ====================
# ...（保留前面的计算不动）...

# 替换为以下非负截断逻辑
lo = bin_ftrunc - q16
hi = q84 - bin_ftrunc
lo = np.clip(lo, 0, None)
hi = np.clip(hi, 0, None)

plt.figure(figsize=(7, 5.5))
plt.errorbar(bin_centers, bin_ftrunc, yerr=[lo, hi], fmt='o', capsize=3, color='blue', label='Empirical $f_{trunc}$: median, 16–84%')
# 画真实的论文 f_trunc 函数，而不是锚点连线
x_plot = np.logspace(-2, 2, 200)
plt.plot(x_plot, f_trunc_paper(x_plot), 'r*--', markersize=8, label='Paper $f_{trunc}$ (Anchors)')
plt.axhline(1.0, color='k', linestyle=':', alpha=0.5)
plt.xscale('log'); plt.yscale('log'); plt.ylim(1e-3, 2); plt.xlim(0.01, 100)
plt.xlabel(r'$x = g_{\rm bar}/a_{0,\mathrm{bg}}$'); plt.ylabel('$f_{trunc}(x)$')
plt.title('Empirical Truncation Factor vs Paper Anchors')
plt.legend(); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(HERE, 'direction2_ftrunc.png'), dpi=300)
print("\n图已保存: direction2_rar_fit.png, direction2_ftrunc.png")