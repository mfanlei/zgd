#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 C18：局部同步压缩 + 真实可见度壳层投影（第一次正向检验）。
Z_loc(r)=sqrt(f(r))=sqrt(1-r^2/R_p^2)，r 为 CAMB 共动距离；R_p=4.4e26 m。
输出：壳层内 Z 的相对展宽；f^{-p/2} (p=1,2,3) 的加权平均相对峰值/均值与 16-84% 展宽。
"""
import json
import numpy as np
import camb

from cmb_paths import RESULTS_DIR, ensure_results_dir

pars = camb.CAMBparams()
pars.set_cosmology(H0=67.4, ombh2=0.02237, omch2=0.1200, tau=0.054, mnu=0.06,
                   num_massive_neutrinos=1, nnu=3.046, omk=0)
res = camb.get_results(pars)

z = np.linspace(600, 1600, 20001)
vis = res.get_background_redshift_evolution(z, vars=['visibility'], format='dict')['visibility']
eta = res.conformal_time(z)
w = vis * np.abs(np.gradient(eta, z))
w /= np.trapezoid(w, z)

Mpc = 3.0856775814913673e22
Rp = 4.4e26 / Mpc
r = res.comoving_radial_distance(z)
f = 1.0 - (r / Rp)**2
Z = np.sqrt(np.maximum(f, 0))

def moments(arr):
    mean = np.trapezoid(arr * w, z)
    std = np.sqrt(np.trapezoid((arr - mean)**2 * w, z))
    order = np.argsort(arr)
    cw = np.cumsum(w[order]); cw /= cw[-1]
    q16 = arr[order][np.searchsorted(cw, 0.16)]
    q50 = arr[order][np.searchsorted(cw, 0.50)]
    q84 = arr[order][np.searchsorted(cw, 0.84)]
    return dict(mean=float(mean), std=float(std), rel_std=float(std/mean),
                q16=float(q16), q50=float(q50), q84=float(q84))

OUT = dict(Rp_Mpc=float(Rp), r_star_Mpc=float(res.comoving_radial_distance(1089.9)),
           f_star=float(1-(res.comoving_radial_distance(1089.9)/Rp)**2),
           f_moments=moments(f), Z_moments=moments(Z), powers={})

print("Rp=%.2f Mpc, r(z*)=%.2f Mpc, f(z*)=%.5f" % (Rp, OUT['r_star_Mpc'], OUT['f_star']))
print("f: mean=%.6f rel_std=%.3f%% q16/q84 rel mean=%.2f%%/%.2f%%" % (
    OUT['f_moments']['mean'], 100*OUT['f_moments']['rel_std'],
    100*(OUT['f_moments']['q16']/OUT['f_moments']['mean']-1),
    100*(OUT['f_moments']['q84']/OUT['f_moments']['mean']-1)))
print("Z=sqrt(f): mean=%.6f rel_std=%.3f%% q16/q84 rel mean=%.2f%%/%.2f%%" % (
    OUT['Z_moments']['mean'], 100*OUT['Z_moments']['rel_std'],
    100*(OUT['Z_moments']['q16']/OUT['Z_moments']['mean']-1),
    100*(OUT['Z_moments']['q84']/OUT['Z_moments']['mean']-1)))

zpk = z[np.argmax(w)]
zmean = np.trapezoid(z*w, z)
fpk = 1-(res.comoving_radial_distance(zpk)/Rp)**2
fmean = 1-(res.comoving_radial_distance(zmean)/Rp)**2
for p in [1,2,3]:
    arr = f**(-p/2)
    mm = moments(arr)
    mm['vs_peak_pct'] = float((mm['mean']/(fpk**(-p/2))-1)*100)
    mm['vs_mean_pct'] = float((mm['mean']/(fmean**(-p/2))-1)*100)
    mm['q16_rel_pct'] = float((mm['q16']/mm['mean']-1)*100)
    mm['q84_rel_pct'] = float((mm['q84']/mm['mean']-1)*100)
    OUT['powers'][p] = mm
    print("p=%d: mean=%.5f vs peak=%+.2f%% vs mean=%+.2f%% q16/q84=%+.2f%%/%+.2f%%" % (
        p, mm['mean'], mm['vs_peak_pct'], mm['vs_mean_pct'], mm['q16_rel_pct'], mm['q84_rel_pct']))

with open(ensure_results_dir() / 'stageC18_results.json', 'w') as fh:
    json.dump(OUT, fh, ensure_ascii=False, indent=2)
print("WROTE stageC18_results.json")