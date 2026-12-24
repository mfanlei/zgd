#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 C14：用 CAMB 真实可见度函数做最后散射壳层的加权检验（第一层：观测端重整）。
- 标准局部复合（CAMB/Planck 基准 cosmology），真实 g(z)=visibility*|deta/dz|。
- 计算 g(z) 的峰、均值、宽度、偏度；对比 C6 的高斯 sigma=34。
- 计算 T/A/V 幂次 (1+z)^p 的加权平均。
- 两锚点 Z(z) 模型：Z(0) 由 omega_c 偏差（按 omega_c∝Z^-m, m=2,3,4）锚定，Z(z*)=1.05；
  Z(z)=Z0*(Z*/Z0)^{ln(1+z)/ln(1+z*)}；计算壳层内 Z 变化与 <Z^-1>,<Z^-2>,<Z^-3>。
"""
import json
import numpy as np
import camb

from cmb_paths import RESULTS_DIR, ensure_results_dir

OUT = {}
def hdr(s):
    print("\n" + "="*72 + "\n" + s + "\n" + "="*72)

# Planck 2018 baseline cosmology
H0, ombh2, omch2, tau, mnu = 67.4, 0.02237, 0.1200, 0.054, 0.06
pars = camb.CAMBparams()
pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, tau=tau, mnu=mnu,
                   num_massive_neutrinos=1, nnu=3.046, omk=0)
res = camb.get_results(pars)

z = np.linspace(600, 1600, 10001)
vis = res.get_background_redshift_evolution(z, vars=['visibility'], format='dict')['visibility']
eta = res.conformal_time(z)
w = vis * np.abs(np.gradient(eta, z))
w /= np.trapezoid(w, z)

zpk = z[np.argmax(w)]
mean = np.trapezoid(z*w, z)
var = np.trapezoid((z-mean)**2*w, z)
std = np.sqrt(var)
skew = np.trapezoid(((z-mean)/std)**3*w, z)
half = w.max()/2
idx = np.where(w >= half)[0]
fwhm = z[idx[-1]] - z[idx[0]]
q16 = z[np.searchsorted(np.cumsum(w)*(z[1]-z[0]), 0.16)]
q50 = z[np.searchsorted(np.cumsum(w)*(z[1]-z[0]), 0.50)]
q84 = z[np.searchsorted(np.cumsum(w)*(z[1]-z[0]), 0.84)]
hdr("CAMB 真实可见度 g(z) 的形状")
print(f"z_peak={zpk:.1f}  mean={mean:.1f}  std={std:.1f}  skew={skew:.3f}")
print(f"FWHM={fwhm:.1f}  q16/q50/q84={q16:.1f}/{q50:.1f}/{q84:.1f}")
print("C6 高斯假设: sigma_z=34, FWHM~80 (明显偏窄)")
OUT["visibility"] = dict(z_peak=float(zpk), z_mean=float(mean), z_std=float(std),
                         skew=float(skew), fwhm=float(fwhm),
                         q16=float(q16), q50=float(q50), q84=float(q84),
                         c6_sigma=34.0, c6_fwhm=80.0)

hdr("真实 g(z) 下 (1+z)^p 的加权平均")
powers = {}
for p in [1, -2, -3]:
    favg = np.trapezoid((1+z)**p * w, z)
    fpk = (1+zpk)**p
    fmean = (1+mean)**p
    powers[p] = dict(avg=float(favg), ratio_peak_pct=float((favg/fpk-1)*100),
                     ratio_mean_pct=float((favg/fmean-1)*100))
    print(f"p={p:+d}: avg={favg:.6e}  vs peak={((favg/fpk-1)*100):+.3f}%  vs mean={((favg/fmean-1)*100):+.3f}%")
OUT["weighted_powers"] = powers

hdr("两锚点 Z(z) 模型")
omega_c_pred, omega_c_obs = 0.12345074568622039, 0.1195
eps0 = omega_c_obs / omega_c_pred - 1   # -3.2%
Zstar = 1.05
ln1pzstar = np.log1p(1089.9)
models = {}
for m in [2, 3, 4]:
    Z0 = (1 + eps0)**(1.0/m)
    alpha = np.log(Zstar/Z0)/ln1pzstar
    Z = Z0 * (1+z)**alpha
    Zmin, Zmax = Z.min(), Z.max()
    dlnZ_shell = np.log(Zstar) - np.log(Z0 * (1+mean)**alpha)
    mom = {p: float(np.trapezoid(Z**(-p)*w, z)) for p in [1, 2, 3]}
    models[m] = dict(Z0=float(Z0), alpha=float(alpha), Zmin=float(Zmin), Zmax=float(Zmax),
                     dlnZ_shell_pct=float(dlnZ_shell*100), moments=mom)
    print(f"m={m}: Z0={Z0:.5f} (Z0-1={ (Z0-1)*100:+.2f}%), alpha={alpha:.3e}, "
          f"Z[min,max]=[{Zmin:.4f},{Zmax:.4f}], 壳层内 dlnZ={dlnZ_shell*100:+.2f}%")
    print(f"      <Z^-1>={mom[1]:.4f}  <Z^-2>={mom[2]:.4f}  <Z^-3>={mom[3]:.4f}")
OUT["two_anchor"] = dict(Zstar=Zstar, eps0=float(eps0), models=models)

hdr("恒定 Z=1.05 对照")
print("<Z^-1>,<Z^-2>,<Z^-3> =", [round(float(1.05**(-p)),4) for p in [1,2,3]])
OUT["constant_Z"] = {str(p): float(1.05**(-p)) for p in [1,2,3]}

with open(ensure_results_dir() / 'stageC14_results.json', 'w') as f:
    json.dump(OUT, f, ensure_ascii=False, indent=2)
print("\nWROTE stageC14_results.json")