#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C4 第三阶段：官方 Planck Plik-lite + low-ell 似然 MCMC
=====================================================
模型：
  - DPL：beta, gamma, delta, wm, wb, As9, ns, tau, A_planck (9 params)
  - LCDM：H0, wm, wb, As9, ns, tau, A_planck (7 params)
似然：
  - Planck 2018 plik_lite TTTEEE + commander low-TT + simall low-EE
  - DESI DR2 13-point BAO (C3 covariance)
  - 暂不接 lensing；不使用 C3 高斯 tau 先验
"""
import os
os.environ.setdefault('CLIPY_NOJAX', '1')

import sys, json, time, argparse
import numpy as np
import emcee
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmb_paths import STARTS_DIR, RESULTS_DIR, ensure_results_dir, first_existing
import stageC4_official_map as c4

if c4.c3 is not None:
    pass

DPL_BOUNDS = np.vstack([c4.c3.DPL_BOUNDS, [0.95, 1.05]])
LCDM_BOUNDS = np.vstack([c4.c3.LCDM_BOUNDS, [0.95, 1.05]])
A_PLANCK_SIGMA = 0.0025  # Planck 2018 absolute calibration prior, Gaussian N(1, 0.0025^2)


def log_prob_dpl(theta):
    theta = np.asarray(theta, float)
    if np.any(theta < DPL_BOUNDS[:, 0]) or np.any(theta > DPL_BOUNDS[:, 1]):
        return -np.inf
    if theta[3] <= theta[4] or theta[0] <= 0 or theta[1] <= 0:
        return -np.inf
    lp, _, _ = c4.eval_dpl(theta, free_a=True)
    if not np.isfinite(lp) or lp < -1e10:
        return -np.inf
    return float(lp - 0.5 * ((theta[-1] - 1.0) / A_PLANCK_SIGMA) ** 2)


def log_prob_lcdm(theta):
    theta = np.asarray(theta, float)
    if np.any(theta < LCDM_BOUNDS[:, 0]) or np.any(theta > LCDM_BOUNDS[:, 1]):
        return -np.inf
    if theta[1] <= theta[2] or theta[0] <= 0:
        return -np.inf
    lp, _, _ = c4.eval_lcdm(theta, free_a=True)
    if not np.isfinite(lp) or lp < -1e10:
        return -np.inf
    return float(lp - 0.5 * ((theta[-1] - 1.0) / A_PLANCK_SIGMA) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['dpl', 'lcdm'], required=True)
    ap.add_argument('--nwalkers', type=int, default=24)
    ap.add_argument('--nsteps', type=int, default=1300)
    ap.add_argument('--burn', type=int, default=300)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    model = args.model
    tag = args.tag or model
    nwalkers, nsteps, burn = args.nwalkers, args.nsteps, args.burn
    if nsteps <= burn:
        raise SystemExit(f'nsteps ({nsteps}) must be greater than burn ({burn})')

    ensure_results_dir()
    if model == 'dpl':
        fn = first_existing(RESULTS_DIR / 'stageC4_dpl_fixedA_map.json', STARTS_DIR / 'stageC4_dpl_fixedA_map.json')
        d = json.load(open(fn))
        xmap = np.r_[np.asarray(d['xmap'], float), 1.0]
        bounds = DPL_BOUNDS
        log_prob = log_prob_dpl
        names = ['beta','gamma','delta','wm','wb','As9','ns','tau','A_planck']
    else:
        fn = first_existing(RESULTS_DIR / 'stageC4_lcdm_fixedA_map.json', STARTS_DIR / 'stageC4_lcdm_fixedA_map.json')
        d = json.load(open(fn))
        xmap = np.r_[np.asarray(d['xmap'], float), 1.0]
        bounds = LCDM_BOUNDS
        log_prob = log_prob_lcdm
        names = ['H0','wm','wb','As9','ns','tau','A_planck']

    ndim = len(xmap)
    rng = np.random.default_rng(20261223)
    scale = (bounds[:, 1] - bounds[:, 0]) * 1e-4
    p0 = xmap + rng.normal(size=(nwalkers, ndim)) * scale
    lo, hi = bounds[:, 0], bounds[:, 1]
    p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)

    lp = np.array([log_prob(x) for x in p0])
    bad = ~np.isfinite(lp)
    tries = 0
    while np.any(bad) and tries < 20:
        for i in np.where(bad)[0]:
            p0[i] = xmap + rng.normal(size=ndim) * scale * 0.2
            p0[i] = np.clip(p0[i], lo + 1e-9, hi - 1e-9)
            lp[i] = log_prob(p0[i])
        bad = ~np.isfinite(lp)
        tries += 1

    print('=' * 70)
    print(f'C4 official likelihood MCMC: {model.upper()}')
    print('likelihood: plik_lite TTTEEE + commander low-TT + simall low-EE + DESI DR2 BAO')
    print('no lensing; A_planck free with Gaussian prior N(1, 0.0025^2); tau prior none')
    print(f'nwalkers={nwalkers}, nsteps={nsteps}, burn={burn}, init finite={np.sum(np.isfinite(lp))}/{nwalkers}')
    print('init log_prob median', np.median(lp), 'max', np.max(lp))
    sys.stdout.flush()

    t0 = time.time()
    nproc = int(os.environ.get('MCMC_NPROC', '1'))
    if nproc <= 1:
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        sampler.run_mcmc(p0, nsteps, progress=False)
    else:
        with Pool(nproc) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool)
            sampler.run_mcmc(p0, nsteps, progress=False)
    dt = time.time() - t0
    chain = sampler.get_chain()
    lnp = sampler.get_log_prob()
    acc = float(np.mean(sampler.acceptance_fraction))
    print(f'MCMC done in {dt:.1f}s; acceptance={acc:.3f}')
    try:
        tau_int = emcee.autocorr.integrated_time(chain, quiet=True)
        print('autocorr tau rough:', np.round(tau_int, 2))
    except Exception as e:
        print('autocorr failed:', e)

    np.savez_compressed(os.path.join(RESULTS_DIR, f'stageC4_{tag}_chain.npz'),
                        chain=chain, lnp=lnp, xmap=xmap, names=np.array(names))
    flat = chain[burn:].reshape(-1, ndim)
    lpflat = lnp[burn:].reshape(-1)
    good = np.isfinite(lpflat)
    flat = flat[good]
    med = np.median(flat, axis=0)
    lo16 = np.percentile(flat, 16, axis=0)
    hi84 = np.percentile(flat, 84, axis=0)
    print(f'posterior median (burn={burn}, N={len(flat)}):')
    for n, m, l, h in zip(names, med, lo16, hi84):
        print(f'  {n:10s} = {m:.6g} [{l:.6g}, {h:.6g}]')
    out = {
        'model': model, 'names': names, 'median': med.tolist(),
        'lo16': lo16.tolist(), 'hi84': hi84.tolist(),
        'nwalkers': nwalkers, 'nsteps': nsteps, 'burn': burn,
        'acceptance': acc, 'wall_sec': dt,
        'x_init': xmap.tolist(),
        'settings': {
            'likelihood': 'Planck18 plik_lite TTTEEE + commander low-TT + simall low-EE + DESI DR2 BAO',
            'lensing': False, 'A_planck': 'free with Gaussian prior N(1, 0.0025^2)', 'tau_prior': 'none',
        },
        'note': 'official Plik-lite + low-l MCMC first pass; no lensing; A_planck Gaussian prior N(1,0.0025^2)',
    }
    json.dump(out, open(os.path.join(RESULTS_DIR, f'stageC4_{tag}_mcmc_summary.json'), 'w'), indent=2, ensure_ascii=False)
    print('written summary and chain')


if __name__ == '__main__':
    main()