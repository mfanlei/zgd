#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P2 长链汇总：读取 1300-step C4 DPL/LCDM chains，输出最终后验、派生量与模型比较。"""
import os, sys, json
import numpy as np
import importlib.util

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmb_paths import RESULTS_DIR, ensure_results_dir
import stageC3_formal_mcmc as c3

BURN = 300
SIG = 0.0025

def get_burn(model):
    fn = os.path.join(RESULTS_DIR, f'stageC4_{model}_mcmc_summary.json')
    if os.path.exists(fn):
        try:
            return int(json.load(open(fn)).get('burn', BURN))
        except Exception:
            pass
    return BURN


def load_summary(model):
    d = np.load(os.path.join(RESULTS_DIR, f'stageC4_{model}_chain.npz'), allow_pickle=True)
    chain = d['chain']
    lnp = d['lnp']
    names = [str(x) for x in d['names']]
    burn = get_burn(model)
    if chain.shape[0] <= burn:
        raise ValueError(f'chain length {chain.shape[0]} <= burn {burn} for {model}')
    flat = chain[burn:].reshape(-1, chain.shape[-1])
    lp = lnp[burn:].reshape(-1)
    good = np.isfinite(lp)
    flat = flat[good]; lp = lp[good]
    loglike = lp + 0.5 * ((flat[:, -1] - 1.0) / SIG) ** 2
    med = np.median(flat, axis=0)
    lo = np.percentile(flat, 16, axis=0)
    hi = np.percentile(flat, 84, axis=0)
    out = {
        'n': int(len(flat)), 'nwalkers': int(chain.shape[1]), 'nsteps': int(chain.shape[0]),
        'burn': int(burn),
        'max_logL': float(loglike.max()), 'median_logL': float(np.median(loglike)),
        'params': {n: [float(m), float(l), float(h)] for n, m, l, h in zip(names, med, lo, hi)},
        'names': names,
    }
    try:
        import emcee
        tau = emcee.autocorr.integrated_time(chain, quiet=True)
        out['autocorr_tau'] = [float(x) for x in tau]
        out['effective_samples_approx'] = [float(len(flat) / x) for x in tau]
    except Exception as e:
        out['autocorr_error'] = str(e)
    # derived
    idx = np.linspace(0, len(flat) - 1, min(4000, len(flat))).astype(int)
    vals = {}
    if model == 'dpl':
        vals['H0'] = []
        vals['rd'] = []
        vals['rs'] = []
        for x in flat[idx]:
            H0, _, _ = c3.dpl_bg(x[:5])
            vals['H0'].append(H0)
            vals['rd'].append(c3.rsound(c3.ZDRAG, x[3], x[4]))
            vals['rs'].append(c3.rsound(c3.ZSTAR, x[3], x[4]))
    else:
        vals['rd'] = []
        vals['rs'] = []
        for x in flat[idx]:
            H0, wm, wb = x[0], x[1], x[2]
            Hf = lambda z: c3.H_lcdm(H0, wm, z)
            vals['rd'].append(c3.rsound(c3.ZDRAG, wm, wb, Hfun=Hf))
            vals['rs'].append(c3.rsound(c3.ZSTAR, wm, wb, Hfun=Hf))
    for k, a in vals.items():
        q = np.percentile(a, [16, 50, 84])
        out['params'][k] = [float(q[1]), float(q[0]), float(q[2])]
    return out, flat, lp


def main():
    dpl, fd, ld = load_summary('dpl')
    lcdm, fl, ll = load_summary('lcdm')
    delta_logL = dpl['max_logL'] - lcdm['max_logL']
    delta_aic = 2 * (9 - 7) - 2 * delta_logL
    # H0 difference by pairing posterior samples (approx independent)
    rng = np.random.default_rng(20261223)
    hd = np.array([c3.dpl_bg(x[:5])[0] for x in fd[:2000]])
    hl = fl[:2000, 0]
    n = 200000
    diff = hd[rng.integers(0, len(hd), n)] - hl[rng.integers(0, len(hl), n)]
    q = np.percentile(diff, [2.5, 16, 50, 84, 97.5])
    out = {
        'description': 'C4 official Plik-lite+low-ell+DESI DR2 BAO MCMC; A_planck Gaussian prior N(1,0.0025^2); no lensing',
        'dpl': dpl, 'lcdm': lcdm,
        'delta_logL_max': float(delta_logL),
        'delta_AIC': float(delta_aic),
        'DeltaH0_DPL_minus_LCDM': {
            'median': float(q[2]), 'lo16': float(q[1]), 'hi84': float(q[3]),
            'lo95': float(q[0]), 'hi95': float(q[4]), 'P_gt0': float(np.mean(diff > 0))
        },
    }
    json.dump(out, open(os.path.join(ensure_results_dir(), 'stageC4_mcmc_comparison.json'), 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()