#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C4 第二阶段：官方 Planck Plik-lite + low-ell 似然 MAP 对比
==========================================================
目的：
  - 用官方 Planck 2018 baseline 的三个似然（plik_lite TTTEEE +
    commander low-TT + simall low-EE）替换 C3 的 binned 对角 CMB 项；
  - 保留 C3 的 DPL / LCDM 背景与前向模型、DESI DR2 BAO；
  - 先从 C3 MAP 出发做局部 MAP 优化，输出官方似然口径下的 MAP/等效 chi2。

注意：
  - 暂不接 lensing；
  - 默认 A_planck=1.0 固定（可用 --free-aplanck 释放）；
  - 不使用 C3 的高斯 tau 先验（低 ell 似然已提供 EE 信息）；
  - 不是 MCMC 后验，只是 MAP 对比与接入验证。
"""
import os
os.environ.setdefault('CLIPY_NOJAX', '1')

import sys, json, time, argparse, importlib.util
import numpy as np
from scipy.optimize import minimize
import clipy

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from cmb_paths import PLANCK_LIKELIHOOD_DIR, STARTS_DIR, RESULTS_DIR, ensure_results_dir

C3_PATH = os.path.join(HERE, 'stageC3_formal_mcmc.py')
BASE = str(PLANCK_LIKELIHOOD_DIR)

# load C3 model functions
spec = importlib.util.spec_from_file_location('c3_model', C3_PATH)
c3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c3)

plik = clipy.clik(os.path.join(BASE, 'hi_l/plik_lite/plik_lite_v22_TTTEEE.clik'))
comm = clipy.clik(os.path.join(BASE, 'low_l/commander/commander_dx12_v3_2_29.clik'))
sim = clipy.clik(os.path.join(BASE, 'low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik'))

LMAX = 2508
ell = np.arange(LMAX + 1, dtype=float)
fac = ell * (ell + 1.0) / (2.0 * np.pi)
fac[0] = 1.0


def official_components(dl, a_planck=1.0):
    """dl shape (>=2509, 4) in CAMB D_l muK^2 -> official loglike components."""
    dl = np.asarray(dl)[:LMAX + 1]
    cl = dl / fac[:, None]
    cls = np.zeros((6, LMAX + 1))
    cls[0, :] = cl[:, 0]
    cls[1, :] = cl[:, 1]
    cls[3, :] = cl[:, 3]
    low = np.zeros((6, 30))
    low[0, :30] = cl[:30, 0]
    low[1, :30] = cl[:30, 1]
    low[3, :30] = cl[:30, 3]
    nuisance = {'A_planck': float(a_planck)}
    return np.array([
        float(plik(cls, nuisance)),
        float(comm(low, nuisance)),
        float(sim(low, nuisance)),
    ])


def c3_map(model):
    fn = os.path.join(STARTS_DIR, f'stageC3_{model}_mcmc_summary.json')
    d = json.load(open(fn))
    return np.asarray(d['xmap'], float)


def eval_dpl(theta, free_a=False):
    b, g, d, wm, wb, As9, ns, tau = theta[:8]
    a = theta[8] if free_a else 1.0
    try:
        dl = c3.dpl_cl([b, g, d, wm, wb], As9 * 1e-9, ns, tau)
        comp = official_components(dl, a)
        bao = c3.bao_res_dpl([b, g, d, wm, wb])
        chi2_bao = float(np.sum(bao * bao))
        return float(np.sum(comp) - 0.5 * chi2_bao), comp, chi2_bao
    except Exception:
        return -1e20, np.array([-1e20]*3), 1e20


def eval_lcdm(theta, free_a=False):
    H0, wm, wb, As9, ns, tau = theta[:6]
    a = theta[6] if free_a else 1.0
    try:
        dl = c3.lcdm_cl(H0, wm, wb, As9 * 1e-9, ns, tau)
        comp = official_components(dl, a)
        bao = c3.bao_res_lcdm(H0, wm, wb)
        chi2_bao = float(np.sum(bao * bao))
        return float(np.sum(comp) - 0.5 * chi2_bao), comp, chi2_bao
    except Exception:
        return -1e20, np.array([-1e20]*3), 1e20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['dpl', 'lcdm'], required=True)
    ap.add_argument('--free-aplanck', action='store_true')
    ap.add_argument('--maxfev', type=int, default=350)
    ap.add_argument('--tag', default='')
    ap.add_argument('--method', default='L-BFGS-B', choices=['Powell','L-BFGS-B','Nelder-Mead'])
    args = ap.parse_args()
    model = args.model
    tag = args.tag or (model + ('_freeA' if args.free_aplanck else '_fixedA'))

    if model == 'dpl':
        base_x0 = c3_map('dpl')
        base_bounds = c3.DPL_BOUNDS
        evaluator = eval_dpl
    else:
        base_x0 = c3_map('lcdm')
        base_bounds = c3.LCDM_BOUNDS
        evaluator = eval_lcdm

    x0 = base_x0.copy()
    bounds = base_bounds.copy()
    if args.free_aplanck:
        x0 = np.r_[x0, 1.0]
        bounds = np.vstack([bounds, [0.95, 1.05]])

    t0 = time.time()
    lp0, comp0, chi2_b0 = evaluator(x0, args.free_aplanck)
    print(f'[{model}] C3 MAP start: logL={lp0:.4f}, components={comp0}, chi2_BAO={chi2_b0:.4f}')

    def obj(x):
        lp, _, _ = evaluator(x, args.free_aplanck)
        return -lp

    if args.method == 'Powell':
        opt = {'maxfev': args.maxfev, 'xtol': 1e-3, 'ftol': 1e-3}
    elif args.method == 'L-BFGS-B':
        opt = {'maxfun': args.maxfev, 'maxiter': max(50, args.maxfev)}
    else:
        opt = {'maxfev': args.maxfev, 'xatol': 1e-3, 'fatol': 1e-3}
    res = minimize(obj, x0, method=args.method, bounds=bounds, options=opt)
    lp1, comp1, chi2_b1 = evaluator(res.x, args.free_aplanck)
    elapsed = time.time() - t0
    print(f'[{model}] MAP done: success={res.success} nfev={res.nfev} time={elapsed:.1f}s')
    print(f'  logL={lp1:.4f}, components={comp1}, chi2_BAO={chi2_b1:.4f}')
    print(f'  x={res.x}')
    if not args.free_aplanck:
        print('  A_planck fixed to 1.0')

    out = {
        'model': model,
        'free_aplanck': bool(args.free_aplanck),
        'x0_c3': x0.tolist(),
        'xmap': res.x.tolist(),
        'logL_start': lp0,
        'logL_map': lp1,
        'components_start': comp0.tolist(),
        'components_map': comp1.tolist(),
        'chi2_BAO_start': chi2_b0,
        'chi2_BAO_map': chi2_b1,
        'success': bool(res.success),
        'nfev': int(res.nfev),
        'wall_sec': elapsed,
        'settings': {
            'likelihood': 'PLANCK2018 baseline plik_lite TTTEEE + commander low-TT + simall low-EE; no lensing',
            'A_planck': 'free' if args.free_aplanck else 'fixed 1.0',
            'tau_prior': 'none (low-ell EE included)',
            'bao': 'DESI DR2 13-point, C3 covariance',
        },
        'note': 'MAP only; not MCMC; official plik_lite + low-l; no lensing',
    }
    fn = os.path.join(ensure_results_dir(), f'stageC4_{tag}_map.json')
    json.dump(out, open(fn, 'w'), indent=2, ensure_ascii=False)
    print('written', fn)


if __name__ == '__main__':
    main()