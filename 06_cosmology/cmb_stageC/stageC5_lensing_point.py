#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3 最小 lensing 稳健性：在固定点上评估 Planck CMB-marged lensing 似然。
不接入 MCMC；只比较 C4 MAP / 固定 DR2 DPL 点的 lensing logL。
输入透镜势按 clipy clik_lensing 约定缩放：C_phi / [ell(ell+1)/(2pi)]^2 的倒数形式，
即 cl_fid 同约定：pp * 2pi / [ell(ell+1)]^2。
"""
import os, sys, json
import numpy as np
import camb
import clipy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cmb_paths import LENS_PATH, STARTS_DIR, RESULTS_DIR, ensure_results_dir, first_existing
import stageC3_formal_mcmc as c3
LMAX = 2500


def lens_scaled(pp):
    ell = np.arange(len(pp), dtype=float)
    fac = ell * (ell + 1.0)
    fac[0] = 1.0
    return pp * 2.0 * np.pi / fac ** 2


def dpl_res_cl_pp(p, As, ns, tau):
    beta, gamma, delta, wm, wb = p[:5]
    H0, H, DM = c3.dpl_bg(p)
    def rho_de(z):
        z = np.asarray(z, float)
        return np.where(z <= c3.ZM,
                        (H(z) / 100.0) ** 2 - wm * (1.0 + z) ** 3 - c3.OMEGA_R * (1.0 + z) ** 4,
                        c3.HR ** 2 - wm - c3.OMEGA_R)
    x = np.linspace(0.0, np.log(1201.0), 4000)
    z = np.expm1(x)
    rho = rho_de(z)
    if np.any(~np.isfinite(rho)) or np.any(rho <= 0):
        raise ValueError('non-positive rho_de')
    w = -1.0 + np.gradient(np.log(rho), x) / 3.0
    w[x > np.log(1.0 + c3.ZM)] = -1.0
    a = 1.0 / (1.0 + z)
    idx = np.argsort(a); a, w = a[idx], w[idx]
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=wb, omch2=wm - wb, mnu=c3.MNU,
                       num_massive_neutrinos=c3.NUM_MASSIVE_NEUTRINOS,
                       nnu=c3.NNU, omk=0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(3000, lens_potential_accuracy=1)
    pars.set_dark_energy_w_a(a, w, dark_energy_model='ppf')
    res = camb.get_results(pars)
    cl = res.get_total_cls(lmax=3000, CMB_unit='muK')
    pp = res.get_lens_potential_cls(lmax=LMAX)[:, 0]
    return res, cl, pp


def lcdm_res_cl_pp(H0, wm, wb, As, ns, tau):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=wb, omch2=wm - wb, mnu=c3.MNU,
                       num_massive_neutrinos=c3.NUM_MASSIVE_NEUTRINOS,
                       nnu=c3.NNU, omk=0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(3000, lens_potential_accuracy=1)
    res = camb.get_results(pars)
    cl = res.get_total_cls(lmax=3000, CMB_unit='muK')
    pp = res.get_lens_potential_cls(lmax=LMAX)[:, 0]
    return res, cl, pp


def point_lensing(lenslkl, pp, A=1.0):
    cls = np.zeros((7, LMAX + 1))
    cls[0, :] = lens_scaled(pp)
    return float(lenslkl(cls, {'A_planck': float(A)}))


def main():
    lenslkl = clipy.clik_lensing(str(LENS_PATH))
    out = {}
    # C4 DPL MAP
    d = json.load(open(first_existing(RESULTS_DIR / 'stageC4_dpl_fixedA_map.json', STARTS_DIR / 'stageC4_dpl_fixedA_map.json')))
    xd = np.asarray(d['xmap'], float)
    res, cl, pp = dpl_res_cl_pp(xd[:5], xd[5] * 1e-9, xd[6], xd[7])
    out['c4_dpl_map'] = {'lens_logL': point_lensing(lenslkl, pp, 1.0), 'pp_max': float(np.max(pp))}
    # C4 LCDM MAP
    l = json.load(open(first_existing(RESULTS_DIR / 'stageC4_lcdm_fixedA_map.json', STARTS_DIR / 'stageC4_lcdm_fixedA_map.json')))
    xl = np.asarray(l['xmap'], float)
    res, cl, pp = lcdm_res_cl_pp(xl[0], xl[1], xl[2], xl[3] * 1e-9, xl[4], xl[5])
    out['c4_lcdm_map'] = {'lens_logL': point_lensing(lenslkl, pp, 1.0), 'pp_max': float(np.max(pp))}
    # fixed DR2 DPL point (early params from P1, background from P1)
    p1 = json.load(open(first_existing(RESULTS_DIR / 'stageC5_fixedDR2_forward.json', STARTS_DIR / 'stageC5_fixedDR2_forward.json')))
    b = p1['dr2_background']['dpl']
    e = p1['fixed_background_planck_fit']['dpl']
    p = np.r_[b['x'], b['wb']]
    res, cl, pp = dpl_res_cl_pp(p[:5], e['As9'] * 1e-9, e['ns'], e['tau'])
    out['fixed_dr2_dpl'] = {'lens_logL': point_lensing(lenslkl, pp, e['A_planck']), 'pp_max': float(np.max(pp))}
    # fiducial-like LCDM at P1 fixed DR2 point
    b2 = p1['dr2_background']['lcdm']; e2 = p1['fixed_background_planck_fit']['lcdm']
    res, cl, pp = lcdm_res_cl_pp(b2['x'][0], b2['x'][1], b2['wb'], e2['As9'] * 1e-9, e2['ns'], e2['tau'])
    out['fixed_dr2_lcdm'] = {'lens_logL': point_lensing(lenslkl, pp, e2['A_planck']), 'pp_max': float(np.max(pp))}
    out['note'] = 'Fixed-point lensing check only; no MCMC; CMB-marged lensing likelihood; A_planck applied.'
    fn = os.path.join(ensure_results_dir(), 'stageC5_lensing_point.json')
    json.dump(out, open(fn, 'w'), indent=2, ensure_ascii=False)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    print('written', fn)


if __name__ == '__main__':
    main()