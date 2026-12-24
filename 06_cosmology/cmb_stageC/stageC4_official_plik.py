#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C4 第一阶段：官方 Planck Plik-lite + low-ell 似然接入冒烟测试
================================================================
目的：
  1. 读取官方 Planck 2018 baseline 的 plik_lite TTTEEE、commander low-TT、
     simall low-EE 似然；
  2. 用 CAMB 的 CMB 谱按官方 clik 约定构造输入；
  3. 在 Planck 2018 基准点做单点 log-likelihood 冒烟测试。

注意：
- 这里只做单点冒烟，不是 MCMC，也不是最终 DPL/LCDM 后验；
- 暂不接入 lensing（需另传 lensing potential C_ell）；
- 官方似然的输出为 log-likelihood（不是 chi2）；
- CAMB get_total_cls 返回 D_ell = l(l+1)C_l/(2pi)，这里显式除以该因子。

"""
import os
os.environ.setdefault("CLIPY_NOJAX", "1")

import json
import numpy as np
import camb
import clipy

from cmb_paths import PLANCK_LIKELIHOOD_DIR, RESULTS_DIR, ensure_results_dir

BASE = str(PLANCK_LIKELIHOOD_DIR)
OUT = str(ensure_results_dir())

PLIK_LITE = os.path.join(BASE, 'hi_l/plik_lite/plik_lite_v22_TTTEEE.clik')
COMMANDER = os.path.join(BASE, 'low_l/commander/commander_dx12_v3_2_29.clik')
SIMALL = os.path.join(BASE, 'low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik')

LMAX = 2508
LOW_LMAX = 29


def camb_dl_to_cl(dl):
    """CAMB D_l -> C_l; dl shape (lmax+1, >=4)."""
    ell = np.arange(dl.shape[0], dtype=float)
    fac = ell * (ell + 1.0) / (2.0 * np.pi)
    fac[0] = 1.0
    return dl / fac[:, None]


def get_camb_cl(H0=67.36, ombh2=0.02237, omch2=0.1200, tau=0.0544,
                As=2.100e-9, ns=0.9649):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=ombh2, omch2=omch2, mnu=0.06,
                       num_massive_neutrinos=1, nnu=3.046, omk=0.0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(LMAX, lens_potential_accuracy=1)
    res = camb.get_results(pars)
    dl = res.get_total_cls(lmax=LMAX, CMB_unit='muK')
    return camb_dl_to_cl(dl)


def make_cl_arrays(cl):
    """cl shape (lmax+1, 4): TT, EE, BB, TE."""
    cls = np.zeros((6, LMAX + 1))
    cls[0, :] = cl[:, 0]   # TT
    cls[1, :] = cl[:, 1]   # EE
    cls[3, :] = cl[:, 3]   # TE
    low = np.zeros((6, LOW_LMAX + 1))
    low[0, :] = cl[:LOW_LMAX + 1, 0]
    low[1, :] = cl[:LOW_LMAX + 1, 1]
    low[3, :] = cl[:LOW_LMAX + 1, 3]
    return cls, low


def main():
    plik = clipy.clik(PLIK_LITE)
    comm = clipy.clik(COMMANDER)
    sim = clipy.clik(SIMALL)

    cl = get_camb_cl()
    cls, low = make_cl_arrays(cl)

    nuisance = {'A_planck': 1.0}
    lp_plik = float(plik(cls, nuisance))
    lp_comm = float(comm(low, nuisance))
    lp_sim = float(sim(low, nuisance))
    total = lp_plik + lp_comm + lp_sim

    print('C4 official Planck likelihood smoke test')
    print('  CAMB TT D_900 = %.6f muK^2, C_900 = %.8f muK^2' % (cl[900, 0] * (900 * 901 / (2 * np.pi)), cl[900, 0]))
    print('  plik_lite TTTEEE logL = %.6f' % lp_plik)
    print('  commander low-TT logL = %.6f' % lp_comm)
    print('  simall low-EE logL    = %.6f' % lp_sim)
    print('  total (no lensing)    = %.6f' % total)

    out = {
        'model': 'Planck 2018 baseline test point',
        'params': {'H0': 67.36, 'ombh2': 0.02237, 'omch2': 0.1200,
                   'tau': 0.0544, 'As': 2.100e-9, 'ns': 0.9649,
                   'mnu': 0.06},
        'loglike': {'plik_lite_TTTEEE': lp_plik,
                    'commander_low_TT': lp_comm,
                    'simall_low_EE': lp_sim,
                    'total_no_lensing': total},
        'note': 'single-point smoke test; no lensing; not MCMC; D_l converted to C_l before clik',
    }
    with open(os.path.join(OUT, 'stageC4_smoke_test.json'), 'w') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()