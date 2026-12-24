#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1：固定 DESI DR2 的 DPL 背景 → Planck Plik-lite + low-ell 前向预测
====================================================================
- 先在 DESI DR2 BAO-only 上拟合背景：
    DPL: beta, gamma, delta, wm（wb 固定为双方共用的 0.02237）
         H0 由 z_m=3 处与标准早期 H(z) 连续匹配得到（与 C4 相同）
    LCDM: H0, wm（wb 同固定）
- 背景锁定后，仅拟合共享的早期参数 As, ns, tau 与 A_planck；
  不再用 CMB 调背景。
- 比较固定 DR2 背景的 DPL 与同口径 ΛCDM 对 Planck 的拟合。
- 这是 C4-compatible L2 口径的前向检验，不是全量 Plik，也不是 ZGD 第一性原理预言。
"""
import os, sys, json, time
import numpy as np
from scipy.optimize import least_squares, minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmb_paths import STARTS_DIR, RESULTS_DIR, ensure_results_dir, first_existing
import stageC4_official_map as c4
import stageC3_formal_mcmc as c3

WB_FIXED = 0.02237
A_SIG = 0.0025
BOUNDS_EARLY = {
    'As9': (1.5, 3.0), 'ns': (0.90, 1.05), 'tau': (0.02, 0.10), 'A': (0.95, 1.05)
}


def fit_dpl_bg():
    """DESI DR2-only DPL background fit, wb fixed."""
    def res(p):
        return c3.bao_res_dpl([p[0], p[1], p[2], p[3], WB_FIXED])
    x0 = np.array([22.25, 13.22, 0.0650, 0.1427])
    lb = np.array([1.0, 1.0, 0.005, 0.11])
    ub = np.array([60.0, 60.0, 0.30, 0.18])
    sol = least_squares(res, x0, bounds=(lb, ub), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    beta, gamma, delta, wm = sol.x
    chi2 = float(2.0 * sol.cost)
    H0, H, DM = c3.dpl_bg([beta, gamma, delta, wm, WB_FIXED])
    rd = float(c3.rsound(c3.ZDRAG, wm, WB_FIXED))
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac)
        sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        cov = None
        sig = np.full(4, np.nan)
    return {
        'model': 'dpl', 'x': [float(beta), float(gamma), float(delta), float(wm)],
        'wb': WB_FIXED, 'H0': float(H0), 'rd': rd, 'chi2_bao': chi2,
        'ndof': int(len(c3.zs) - 4), 'success': bool(sol.success),
        'sig': [float(x) for x in sig],
        'x0': [22.25, 13.22, 0.0650, 0.1427],
        'bounds': {'lb': lb.tolist(), 'ub': ub.tolist()},
    }


def fit_lcdm_bg():
    """DESI DR2-only LCDM background fit, wb fixed to same anchor."""
    def res(p):
        return c3.bao_res_lcdm(p[0], p[1], WB_FIXED)
    x0 = np.array([68.85, 0.1409])
    lb = np.array([55.0, 0.11])
    ub = np.array([75.0, 0.18])
    sol = least_squares(res, x0, bounds=(lb, ub), xtol=1e-12, ftol=1e-12, gtol=1e-12)
    H0, wm = sol.x
    chi2 = float(2.0 * sol.cost)
    try:
        cov = np.linalg.inv(sol.jac.T @ sol.jac)
        sig = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        sig = np.full(2, np.nan)
    return {
        'model': 'lcdm', 'x': [float(H0), float(wm)], 'wb': WB_FIXED,
        'chi2_bao': chi2, 'ndof': int(len(c3.zs) - 2),
        'success': bool(sol.success),
        'sig': [float(x) for x in sig],
        'x0': [68.85, 0.1409], 'bounds': {'lb': lb.tolist(), 'ub': ub.tolist()},
    }


def eval_fixed_dpl(early, bg):
    """early = [As9, ns, tau, A_planck]; returns raw CMB logL components, logpost."""
    As9, ns, tau, A = early
    theta = np.r_[bg['x'], WB_FIXED, As9, ns, tau, A]
    lp_total, comp, chi2_bao = c4.eval_dpl(theta, free_a=True)
    # lp_total = sum(comp) - 0.5*chi2_bao; c4 does not include A_planck prior
    cmb_raw = float(np.sum(comp))
    logpost = cmb_raw - 0.5 * ((A - 1.0) / A_SIG) ** 2
    return cmb_raw, logpost, np.asarray(comp, float), float(chi2_bao)


def eval_fixed_lcdm(early, bg):
    H0, wm = bg['x']
    As9, ns, tau, A = early
    theta = np.r_[H0, wm, WB_FIXED, As9, ns, tau, A]
    lp_total, comp, chi2_bao = c4.eval_lcdm(theta, free_a=True)
    cmb_raw = float(np.sum(comp))
    logpost = cmb_raw - 0.5 * ((A - 1.0) / A_SIG) ** 2
    return cmb_raw, logpost, np.asarray(comp, float), float(chi2_bao)


def optimize_early(model, bg, x0):
    bounds = BOUNDS_EARLY
    keys = ['As9', 'ns', 'tau', 'A']
    lo = np.array([bounds[k][0] for k in keys])
    hi = np.array([bounds[k][1] for k in keys])
    x0 = np.clip(np.asarray(x0, float), lo + 1e-6, hi - 1e-6)
    eval_fn = eval_fixed_dpl if model == 'dpl' else eval_fixed_lcdm

    def obj(x):
        try:
            raw, lp, comp, chi2 = eval_fn(x, bg)
            if not np.isfinite(lp) or lp < -1e12:
                return 1e30
            return -lp
        except Exception:
            return 1e30

    res = minimize(obj, x0, method='L-BFGS-B', bounds=list(zip(lo, hi)),
                   options={'maxiter': 80, 'ftol': 1e-8, 'eps': 1e-4})
    if (not res.success) or (res.fun > 1e20):
        res2 = minimize(obj, x0, method='Powell', bounds=list(zip(lo, hi)),
                        options={'maxiter': 60, 'ftol': 1e-8, 'xtol': 1e-6})
        if res2.fun < res.fun:
            res = res2
    x = np.asarray(res.x, float)
    raw, lp, comp, chi2 = eval_fn(x, bg)
    return {
        'x': x.tolist(), 'As9': float(x[0]), 'ns': float(x[1]),
        'tau': float(x[2]), 'A_planck': float(x[3]),
        'cmb_logL_raw': float(raw), 'logpost': float(lp),
        'components': comp.tolist(), 'chi2_bao_at_fixed': float(chi2),
        'success': bool(res.success), 'message': str(res.message),
        'nfev': int(getattr(res, 'nfev', -1)),
    }


def main():
    t0 = time.time()
    print('=' * 78)
    print('P1 fixed-DR2 DPL -> Planck forward prediction')
    print('DR2-only background fit; wb fixed =', WB_FIXED)
    bg_dpl = fit_dpl_bg()
    print('DPL DR2 bg:', 'beta=%.6f gamma=%.6f delta=%.7f wm=%.6f H0=%.4f rd=%.4f chi2=%.4f' % (
        *bg_dpl['x'], bg_dpl['H0'], bg_dpl['rd'], bg_dpl['chi2_bao']))
    bg_lcdm = fit_lcdm_bg()
    print('LCDM DR2 bg:', 'H0=%.4f wm=%.6f chi2=%.4f' % (
        *bg_lcdm['x'], bg_lcdm['chi2_bao']))

    # initial early params from C4 MAP (or fallback)
    x0_d = [2.14, 0.966, 0.063, 1.000]
    x0_l = [2.13, 0.969, 0.063, 1.000]
    try:
        d_map = json.load(open(first_existing(RESULTS_DIR / 'stageC4_dpl_fixedA_map.json', STARTS_DIR / 'stageC4_dpl_fixedA_map.json')))
        xm = np.asarray(d_map['xmap'], float)
        x0_d = [float(xm[5]), float(xm[6]), float(xm[7]), 1.0]
    except Exception as e:
        print('DPL MAP start fallback:', e)
    try:
        l_map = json.load(open(first_existing(RESULTS_DIR / 'stageC4_lcdm_fixedA_map.json', STARTS_DIR / 'stageC4_lcdm_fixedA_map.json')))
        xm = np.asarray(l_map['xmap'], float)
        x0_l = [float(xm[3]), float(xm[4]), float(xm[5]), 1.0]
    except Exception as e:
        print('LCDM MAP start fallback:', e)

    print('\nOptimizing early params with DR2 background fixed ...')
    dpl_early = optimize_early('dpl', bg_dpl, x0_d)
    print('DPL fixed-DR2:', 'logL_raw=%.5f logpost=%.5f comp=%s' % (
        dpl_early['cmb_logL_raw'], dpl_early['logpost'], dpl_early['components']))
    print('  early:', 'As9=%.6f ns=%.6f tau=%.6f A=%.6f success=%s' % (
        dpl_early['As9'], dpl_early['ns'], dpl_early['tau'], dpl_early['A_planck'], dpl_early['success']))

    lcdm_early = optimize_early('lcdm', bg_lcdm, x0_l)
    print('LCDM DR2-fixed:', 'logL_raw=%.5f logpost=%.5f comp=%s' % (
        lcdm_early['cmb_logL_raw'], lcdm_early['logpost'], lcdm_early['components']))
    print('  early:', 'As9=%.6f ns=%.6f tau=%.6f A=%.6f success=%s' % (
        lcdm_early['As9'], lcdm_early['ns'], lcdm_early['tau'], lcdm_early['A_planck'], lcdm_early['success']))

    delta_raw = dpl_early['cmb_logL_raw'] - lcdm_early['cmb_logL_raw']
    delta_post = dpl_early['logpost'] - lcdm_early['logpost']
    print('\nDPL - LCDM: Delta logL_raw = %.5f, Delta logpost = %.5f' % (delta_raw, delta_post))
    out = {
        'description': 'P1 fixed DR2 background + standard early anchor; Planck Plik-lite + low-ell; no lensing; no BAO in CMB likelihood',
        'wb_fixed': WB_FIXED,
        'a_planck_sigma': A_SIG,
        'dr2_background': {'dpl': bg_dpl, 'lcdm': bg_lcdm},
        'fixed_background_planck_fit': {'dpl': dpl_early, 'lcdm': lcdm_early},
        'delta_logL_raw_dpl_minus_lcdm': float(delta_raw),
        'delta_logpost_dpl_minus_lcdm': float(delta_post),
        'wall_sec': time.time() - t0,
        'note': 'Early params As, ns, tau, A_planck are shared and fitted to Planck; background is fixed by DESI DR2 only. Not a full Planck analysis.'
    }
    outfn = os.path.join(ensure_results_dir(), 'stageC5_fixedDR2_forward.json')
    json.dump(out, open(outfn, 'w'), indent=2, ensure_ascii=False)
    print('written', outfn)
    print('wall %.1f s' % (time.time() - t0))


if __name__ == '__main__':
    main()