import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')

G, KPC, KM = 6.67430e-11, 3.085677581e19, 1000.0
a0_ZGD = 2.04e-10
GAS_HE_FACTOR, ML_DISK, ML_BUL = 1.0, 0.5, 0.7

DF = pd.read_csv('MassModels_Lelli2016c.mrt.txt', sep=r'\s+', skiprows=25, header=None,
                 names=['ID','D','R','Vobs','e_Vobs','Vgas','Vdisk','Vbul','SBdisk','SBbul'])
DF = DF.dropna(subset=['ID'])
DF['Vbar'] = np.sqrt(GAS_HE_FACTOR*DF['Vgas']**2 + ML_DISK*DF['Vdisk']**2 + ML_BUL*DF['Vbul']**2)
DF['R_m'] = DF['R'] * KPC
DF['g_obs'] = (DF['Vobs'] * KM)**2 / DF['R_m']
DF['g_bar'] = (DF['Vbar'] * KM)**2 / DF['R_m']
data = DF[(DF['g_obs'] > 0) & (DF['g_bar'] > 0)].copy()
data['x'] = data['g_bar'] / a0_ZGD
data['nu_obs'] = data['g_obs'] / data['g_bar']

def nu_ZGD(x, g): return 1.0 + g / np.sqrt(x)

# 【关键修改】：MOND 的 aM 固定为 1.20e-10，不再自由拟合
def nu_MOND_fix(x): return 0.5 + np.sqrt(0.25 + 1.20e-10 / (x * a0_ZGD))

popt_zgd, _ = curve_fit(nu_ZGD, data['x'], data['nu_obs'], p0=[0.6], bounds=(0, 2))
g_RAR = popt_zgd[0]

def f_trunc_paper(x):
    lx = np.log10(np.clip(x, 1e-30, None)); f = np.ones_like(lx)
    m = x > 0.2
    f[m] = 10**np.interp(lx[m], np.log10([0.2, 1, 5, 1e5]), np.log10([1, 0.5, 0.1, 1e-5]))
    return f

xv, nv, idv = data['x'].values, data['nu_obs'].values, data['ID'].values
nu_bare = 1 + g_RAR / np.sqrt(xv)
nu_full = 1 + f_trunc_paper(xv) * g_RAR / np.sqrt(xv)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
x_grid = np.logspace(-3, 3, 200)

ax = axes[0]
ax.scatter(np.log10(data['x']), np.log10(data['nu_obs']), s=2, alpha=0.1, color='gray')
ax.plot(np.log10(x_grid), np.log10(nu_ZGD(x_grid, g_RAR)), 'r-', lw=2,
        label=rf'ZGD bare ($g_{{\rm RAR}}$={g_RAR:.2f})')
# 图例更新
ax.plot(np.log10(x_grid), np.log10(nu_MOND_fix(x_grid)), 'k--', lw=2,
        label=r'MOND ($a_M$=1.20$\times 10^{-10}$)')
ax.set_xlabel(r'$\log_{10}(g_{\rm bar}/a_0)$')
ax.set_ylabel(r'$\log_{10}(\nu = g_{\rm obs}/g_{\rm bar})$')
ax.set_title('Radial Acceleration Relation')
ax.legend(); ax.grid(alpha=0.3)

ax = axes[1]
edges = np.linspace(-3, 3, 30); lxv = np.log10(xv)
for name, nm, col, mk in [('bare', nu_bare, 'r', 'o'), ('with $f_{trunc}$', nu_full, 'b', 's')]:
    r = np.log10(nv / nm); c, mm, ee = [], [], []
    for k in range(len(edges)-1):
        m = (lxv >= edges[k]) & (lxv < edges[k+1])
        if m.sum() < 15: continue
        c.append(lxv[m].mean()); mm.append(np.median(r[m]))
        ee.append(r[m].std(ddof=1) / np.sqrt(len(np.unique(idv[m]))))
    ax.errorbar(c, mm, yerr=ee, fmt=mk+'-', color=col, capsize=2, label=name)
ax.axhline(0, color='k', ls='--')
ax.set_xlabel(r'$\log_{10}(g_{\rm bar}/a_0)$')
ax.set_ylabel(r'median $\log_{10}(\nu_{\rm obs}/\nu_{\rm model})$')
ax.set_title('ZGD residuals: bare vs truncated')
ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('direction2_rar_fit.png', dpi=300)
print("图已重画，MOND曲线已改用1.20")