#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段 C3：共享模型函数 + 旧版 binned 对角 MCMC
=================================================
本文件当前作为 C4/C5 的共享模型库使用（DPL/LCDM 背景、CAMB 谱、DESI BAO
残差与参数边界）。文件末尾的 main() 仍保留早期 binned 对角 CMB 拟合，
不是 Appendix P 的官方 Plik-lite 结果；Appendix P 的官方似然链见
stageC4_official_*.py。
限制（必须在结果中保留）：
- 仍使用 Planck 2018 binned TT/TE/EE 对角误差，不是官方 Plik/clik 全协方差似然；
- 官方 likelihood 数据包 COM_Likelihood_Data-baseline_R3.00.tar.gz 下载过慢（PLA 限速），
  当前只在 clipy-like 中准备好了读取库，尚未跑通官方 Plik；
- DPL 用 tabulated w(a)+CAMB PPF；z_m=3 固定；BAO=DSEI DR2 13 点协方差。
"""
import os, sys, json, time, csv, argparse
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import interp1d
from scipy.optimize import least_squares
from scipy.linalg import cholesky, solve_triangular
import camb
import emcee
from multiprocessing import Pool

from cmb_paths import PLANCK_BINNED_DIR, DESI_DIR, RESULTS_DIR

BASE = PLANCK_BINNED_DIR
OUT = RESULTS_DIR
BBASE = DESI_DIR
HR = 0.6736
OMEGA_R = 4.183629e-5
OMEGA_GAMMA = 2.472964e-5
ALPHA = 1000.0
ZM = 3.0
C_KM = 299792.458
ZSTAR = 1089.92
ZDRAG = 1059.94
AS0 = 2.1e-9
NS0 = 0.9649
TAU0 = 0.0544
TAU_PRIOR_SIG = 0.0073  # Planck 2018 lowE anchor (Gaussian approximation; only used when TAU_PRIOR=1)
TAU_PRIOR = True
MNU = 0.06  # Planck 2018 baseline neutrino mass sum [eV]
NUM_MASSIVE_NEUTRINOS = 1
NNU = 3.046

# ---------------- data ----------------
def load_cmb(name):
    d = np.loadtxt(os.path.join(BASE, name))
    return d[:, 0], d[:, 1], (d[:, 2] + d[:, 3]) / 2.0

lTT, DTT, eTT = load_cmb('COM_PowerSpect_CMB-TT-binned_R3.01.txt')
lTE, DTE, eTE = load_cmb('COM_PowerSpect_CMB-TE-binned_R3.02.txt')
lEE, DEE, eEE = load_cmb('COM_PowerSpect_CMB-EE-binned_R3.02.txt')
NCMB = len(lTT) + len(lEE) + len(lTE)

omp = {'DV_over_rs': 0, 'DM_over_rs': 1, 'DH_over_rs': 2}
zs, vals, typs = [], [], []
for line in open(os.path.join(BBASE, 'desi_gaussian_bao_ALL_GCcomb_mean.txt')):
    if line.startswith('#') or not line.strip():
        continue
    p = line.split()
    zs.append(float(p[0])); vals.append(float(p[1])); typs.append(omp[p[2]])
zs, vals, typs = np.array(zs), np.array(vals), np.array(typs)
L_bao = cholesky(np.loadtxt(os.path.join(BBASE, 'desi_gaussian_bao_ALL_GCcomb_cov.txt')), lower=True)
NBAO = len(zs)

# ---------------- background ----------------
def Hstd(wm, z):
    z = np.asarray(z, float)
    return 100.0 * np.sqrt(wm * (1.0 + z) ** 3 + OMEGA_R * (1.0 + z) ** 4 + HR ** 2 - wm - OMEGA_R)

def H_lcdm(H0, wm, z):
    z = np.asarray(z, float)
    h2 = (H0 / 100.0) ** 2
    return 100.0 * np.sqrt(wm * (1.0 + z) ** 3 + OMEGA_R * (1.0 + z) ** 4 + h2 - wm - OMEGA_R)

def cs(z, wb):
    return C_KM / np.sqrt(3.0 * (1.0 + 3.0 * wb / (4.0 * OMEGA_GAMMA) / (1.0 + np.asarray(z, float))))

def rsound(zlo, wm, wb, Hfun=None):
    if Hfun is None:
        Hfun = lambda z: Hstd(wm, z)
    return quad(lambda z: cs(z, wb) / Hfun(z), zlo, np.inf, epsabs=1e-10, epsrel=1e-10, limit=400)[0]

def br(z, b, g, a=ALPHA):
    z = np.asarray(z, float)
    return ((1.0 + z) ** b + a * (1.0 + z) ** g) / (1.0 + a)

def dpl_bg(p):
    beta, gamma, delta, wm, wb = p[:5]
    Bzm = br(ZM, beta, gamma)
    H0 = Hstd(wm, ZM) / Bzm ** delta
    def H(z):
        return H0 * br(z, beta, gamma) ** delta
    def DM(z):
        return quad(lambda zp: C_KM / H(zp), 0.0, float(z), epsabs=1e-10, epsrel=1e-10, limit=300)[0]
    return H0, H, DM

def bao_res_dpl(p):
    beta, gamma, delta, wm, wb = p[:5]
    H0, H, DM = dpl_bg(p)
    rd = rsound(ZDRAG, wm, wb)
    out = []
    for z, t in zip(zs, typs):
        h = H(z)
        if t == 0:
            dm = DM(z) / rd
            out.append((z * dm ** 2 * C_KM / (h * rd)) ** (1.0 / 3.0))
        elif t == 1:
            out.append(DM(z) / rd)
        else:
            out.append(C_KM / (h * rd))
    return solve_triangular(L_bao, np.array(out) - vals, lower=True)

def bao_res_lcdm(H0, wm, wb):
    Hfun = lambda z: H_lcdm(H0, wm, z)
    rd = rsound(ZDRAG, wm, wb, Hfun=Hfun)
    def DM(z):
        return quad(lambda zp: C_KM / Hfun(zp), 0.0, float(z), epsabs=1e-10, epsrel=1e-10, limit=300)[0]
    out = []
    for z, t in zip(zs, typs):
        h = Hfun(z)
        if t == 0:
            dm = DM(z) / rd
            out.append((z * dm ** 2 * C_KM / (h * rd)) ** (1.0 / 3.0))
        elif t == 1:
            out.append(DM(z) / rd)
        else:
            out.append(C_KM / (h * rd))
    return solve_triangular(L_bao, np.array(out) - vals, lower=True)

# ---------------- CMB residual ----------------
def cmb_res_from_cl(cl):
    ell = np.arange(cl.shape[0])
    mTT = interp1d(ell[2:], cl[2:, 0], kind='cubic', fill_value='extrapolate')(lTT)
    mEE = interp1d(ell[2:], cl[2:, 1], kind='cubic', fill_value='extrapolate')(lEE)
    mTE = interp1d(ell[2:], cl[2:, 3], kind='cubic', fill_value='extrapolate')(lTE)
    return np.r_[(mTT - DTT) / eTT, (mEE - DEE) / eEE, (mTE - DTE) / eTE]

def dpl_cl(p, As, ns, tau):
    beta, gamma, delta, wm, wb = p[:5]
    H0, H, DM = dpl_bg(p)
    def rho_de(z):
        z = np.asarray(z, float)
        return np.where(z <= ZM,
                        (H(z) / 100.0) ** 2 - wm * (1.0 + z) ** 3 - OMEGA_R * (1.0 + z) ** 4,
                        HR ** 2 - wm - OMEGA_R)
    x = np.linspace(0.0, np.log(1201.0), 4000)
    z = np.expm1(x)
    rho = rho_de(z)
    if np.any(~np.isfinite(rho)) or np.any(rho <= 0):
        raise ValueError('non-positive rho_de')
    w = -1.0 + np.gradient(np.log(rho), x) / 3.0
    w[x > np.log(1.0 + ZM)] = -1.0
    a = 1.0 / (1.0 + z)
    idx = np.argsort(a)
    a, w = a[idx], w[idx]
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=wb, omch2=wm - wb, mnu=MNU,
                       num_massive_neutrinos=NUM_MASSIVE_NEUTRINOS, nnu=NNU, omk=0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(3000, lens_potential_accuracy=1)
    pars.set_dark_energy_w_a(a, w, dark_energy_model='ppf')
    res = camb.get_results(pars)
    cl = res.get_total_cls(lmax=3000, CMB_unit='muK')
    return cl

def lcdm_cl(H0, wm, wb, As, ns, tau):
    pars = camb.CAMBparams()
    pars.set_cosmology(H0=H0, ombh2=wb, omch2=wm - wb, mnu=MNU,
                       num_massive_neutrinos=NUM_MASSIVE_NEUTRINOS, nnu=NNU, omk=0, tau=tau)
    pars.InitPower.set_params(As=As, ns=ns)
    pars.set_for_lmax(3000, lens_potential_accuracy=1)
    res = camb.get_results(pars)
    return res.get_total_cls(lmax=3000, CMB_unit='muK')

# ---------------- theta definitions ----------------
# DPL theta: beta, gamma, delta, wm, wb, As9, ns, tau
DPL_BOUNDS = np.array([[1.0, 60.0], [1.0, 60.0], [0.005, 0.30],
                       [0.11, 0.18], [0.019, 0.027], [1.5, 3.0],
                       [0.90, 1.05], [0.02, 0.10]])
# LCDM theta: H0, wm, wb, As9, ns, tau
LCDM_BOUNDS = np.array([[55.0, 75.0], [0.11, 0.18], [0.019, 0.027],
                        [1.5, 3.0], [0.90, 1.05], [0.02, 0.10]])

def dpl_resid(theta):
    b, g, d, wm, wb, As9, ns, tau = theta
    p = np.array([b, g, d, wm, wb])
    try:
        cl = dpl_cl(p, As9 * 1e-9, ns, tau)
        r = np.r_[cmb_res_from_cl(cl), bao_res_dpl(p)]
        if TAU_PRIOR:
            r = np.r_[r, (tau - TAU0) / TAU_PRIOR_SIG]
        if np.all(np.isfinite(r)):
            return r
    except Exception:
        pass
    return np.full(NCMB + NBAO + (1 if TAU_PRIOR else 0), 1e6)

def lcdm_resid(theta):
    H0, wm, wb, As9, ns, tau = theta
    try:
        cl = lcdm_cl(H0, wm, wb, As9 * 1e-9, ns, tau)
        r = np.r_[cmb_res_from_cl(cl), bao_res_lcdm(H0, wm, wb)]
        if TAU_PRIOR:
            r = np.r_[r, (tau - TAU0) / TAU_PRIOR_SIG]
        if np.all(np.isfinite(r)):
            return r
    except Exception:
        pass
    return np.full(NCMB + NBAO + (1 if TAU_PRIOR else 0), 1e6)

# ---------------- likelihood ----------------
def make_log_prob(model):
    bounds = DPL_BOUNDS if model == 'dpl' else LCDM_BOUNDS
    lo, hi = bounds[:, 0], bounds[:, 1]
    def log_prob(theta):
        theta = np.asarray(theta, float)
        if np.any(theta < lo) or np.any(theta > hi):
            return -np.inf
        if model == 'dpl':
            b, g, d, wm, wb = theta[:5]
            if wm <= wb:
                return -np.inf
            try:
                r = dpl_resid(theta)
                if not np.all(np.isfinite(r)):
                    return -np.inf
                return -0.5 * float(np.sum(r * r))
            except Exception:
                return -np.inf
        else:
            H0, wm, wb = theta[:3]
            if wm <= wb or H0 <= 0:
                return -np.inf
            try:
                r = lcdm_resid(theta)
                if not np.all(np.isfinite(r)):
                    return -np.inf
                return -0.5 * float(np.sum(r * r))
            except Exception:
                return -np.inf
    return log_prob

def log_prob_dpl(theta):
    theta = np.asarray(theta, float)
    b, g, d, wm, wb, As9, ns, tau = theta
    if np.any(theta < DPL_BOUNDS[:, 0]) or np.any(theta > DPL_BOUNDS[:, 1]):
        return -np.inf
    if wm <= wb:
        return -np.inf
    try:
        r = dpl_resid(theta)
        if not np.all(np.isfinite(r)):
            return -np.inf
        return -0.5 * float(np.sum(r * r))
    except Exception:
        return -np.inf

def log_prob_lcdm(theta):
    theta = np.asarray(theta, float)
    H0, wm, wb, As9, ns, tau = theta
    if np.any(theta < LCDM_BOUNDS[:, 0]) or np.any(theta > LCDM_BOUNDS[:, 1]):
        return -np.inf
    if wm <= wb or H0 <= 0:
        return -np.inf
    try:
        r = lcdm_resid(theta)
        if not np.all(np.isfinite(r)):
            return -np.inf
        return -0.5 * float(np.sum(r * r))
    except Exception:
        return -np.inf

# ---------------- main ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['dpl', 'lcdm'], required=True)
    ap.add_argument('--nwalkers', type=int, default=24)
    ap.add_argument('--nsteps', type=int, default=500)
    ap.add_argument('--burn', type=int, default=200)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    model = args.model
    tag = args.tag or model
    nwalkers, nsteps, burn = args.nwalkers, args.nsteps, args.burn
    log = []
    def say(s=''):
        print(s, flush=True); log.append(str(s))

    say('=' * 80)
    say(f'阶段 C3 正式化 MCMC：{model.upper()}  CMB binned 对角 + DESI DR2 BAO')
    say('=' * 80)
    say(f'CMB bins={NCMB} + BAO={NBAO}; As/ns/tau FREE; z_m={ZM} fixed; mnu={MNU}, num_massive={NUM_MASSIVE_NEUTRINOS}, Neff={NNU}')
    say('NOTE: binned diagonal only; official Planck Plik likelihood NOT used (download blocked/slow).')
    say(f'nwalkers={nwalkers}, nsteps={nsteps}, burn={burn}')

    if model == 'dpl':
        x0 = np.array([20.70, 12.11, 0.07150, 0.14213, 0.022395,
                       AS0 / 1e-9, NS0, TAU0])
        resid = dpl_resid
        bounds = DPL_BOUNDS
    else:
        x0 = np.array([67.576, 0.14234, 0.022264, AS0 / 1e-9, NS0, TAU0])
        resid = lcdm_resid
        bounds = LCDM_BOUNDS

    # MAP by least squares
    t0 = time.time()
    sol = least_squares(resid, x0, bounds=(bounds[:, 0], bounds[:, 1]),
                        xtol=1e-8, ftol=1e-8, gtol=1e-8, max_nfev=120)
    tmap = time.time() - t0
    chi2_map = float(2.0 * sol.cost)
    say(f'\n[MAP least_squares] success={sol.success} nfev={sol.nfev} time={tmap:.1f}s chi2={chi2_map:.2f}')

    if model == 'dpl':
        b, g, d, wm, wb, As9, ns, tau = sol.x
        r = dpl_resid(sol.x)
        c_cmb = float(np.sum(r[:NCMB] ** 2)); c_bao = float(np.sum(r[NCMB:NCMB+NBAO] ** 2)); c_tau = float(np.sum(r[NCMB+NBAO:] ** 2))
        H0, H, DM = dpl_bg([b, g, d, wm, wb])
        rd = rsound(ZDRAG, wm, wb)
        rs = rsound(ZSTAR, wm, wb)
        say(f'  beta={b:.4f}, gamma={g:.4f}, delta={d:.5f}, wm={wm:.5f}, wb={wb:.6f}')
        say(f'  As={As9*1e-9:.4e}, ns={ns:.4f}, tau={tau:.4f}')
        say(f'  H0={H0:.3f}, rd={rd:.3f}, rs={rs:.3f}')
        say(f'  chi2_CMB={c_cmb:.2f}, chi2_BAO={c_bao:.2f}, chi2_tau_prior={c_tau:.2f}, total={chi2_map:.2f}')
    else:
        H0, wm, wb, As9, ns, tau = sol.x
        r = lcdm_resid(sol.x)
        c_cmb = float(np.sum(r[:NCMB] ** 2)); c_bao = float(np.sum(r[NCMB:NCMB+NBAO] ** 2)); c_tau = float(np.sum(r[NCMB+NBAO:] ** 2))
        rd = rsound(ZDRAG, wm, wb, Hfun=lambda z: H_lcdm(H0, wm, z))
        rs = rsound(ZSTAR, wm, wb, Hfun=lambda z: H_lcdm(H0, wm, z))
        say(f'  H0={H0:.3f}, wm={wm:.5f}, wb={wb:.6f}')
        say(f'  As={As9*1e-9:.4e}, ns={ns:.4f}, tau={tau:.4f}')
        say(f'  rd={rd:.3f}, rs={rs:.3f}')
        say(f'  chi2_CMB={c_cmb:.2f}, chi2_BAO={c_bao:.2f}, chi2_tau_prior={c_tau:.2f}, total={chi2_map:.2f}')

    # initialize walkers near MAP
    ndim = len(x0)
    scale = (bounds[:, 1] - bounds[:, 0]) * 1e-4
    rng = np.random.default_rng(20261222)
    p0 = sol.x + rng.normal(size=(nwalkers, ndim)) * scale
    # clip to bounds, ensure finite
    lo, hi = bounds[:, 0], bounds[:, 1]
    p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
    log_prob = log_prob_dpl if model == 'dpl' else log_prob_lcdm
    lp = np.array([log_prob(x) for x in p0])
    bad = ~np.isfinite(lp)
    tries = 0
    while np.any(bad) and tries < 20:
        for i in np.where(bad)[0]:
            p0[i] = sol.x + rng.normal(size=ndim) * scale * 0.2
            p0[i] = np.clip(p0[i], lo + 1e-9, hi - 1e-9)
            lp[i] = log_prob(p0[i])
        bad = ~np.isfinite(lp); tries += 1
    say(f'  init finite: {np.sum(np.isfinite(lp))}/{nwalkers}')

    # MCMC with pool
    nproc = int(os.environ.get('MCMC_NPROC', '1'))
    t0 = time.time()
    if nproc <= 1:
        say('  running serial emcee (camb OpenMP threads controlled by env) ...')
        sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob)
        sampler.run_mcmc(p0, nsteps, progress=False)
    else:
        say(f'  starting Pool({nproc}) ...')
        with Pool(nproc) as pool:
            sampler = emcee.EnsembleSampler(nwalkers, ndim, log_prob, pool=pool)
            sampler.run_mcmc(p0, nsteps, progress=False)
    dt = time.time() - t0
    chain = sampler.get_chain()
    lnp = sampler.get_log_prob()
    say(f'  MCMC done in {dt:.1f}s; acceptance={np.mean(sampler.acceptance_fraction):.3f}')
    # autocorr
    try:
        tau_int = emcee.autocorr.integrated_time(chain, quiet=True)
        say('  autocorr tau (steps, rough): ' + ', '.join(f'{x:.1f}' for x in tau_int))
    except Exception as e:
        say(f'  autocorr failed: {e}')

    # save full chain
    np.savez_compressed(os.path.join(OUT, f'stageC3_{tag}_chain.npz'),
                        chain=chain, lnp=lnp, xmap=sol.x, chi2map=chi2_map,
                        model=model)
    # summary
    flat = chain[burn:].reshape(-1, ndim)
    lpflat = lnp[burn:].reshape(-1)
    # remove -inf if any
    good = np.isfinite(lpflat)
    flat = flat[good]; lpflat = lpflat[good]
    med = np.median(flat, axis=0)
    lo16 = np.percentile(flat, 16, axis=0)
    hi84 = np.percentile(flat, 84, axis=0)
    say(f'\n[Posterior summary, burn={burn}, N={len(flat)}]')
    if model == 'dpl':
        names = ['beta','gamma','delta','wm','wb','As9','ns','tau']
    else:
        names = ['H0','wm','wb','As9','ns','tau']
    for n, m, l, h in zip(names, med, lo16, hi84):
        say(f'  {n:6s} = {m:.6g}  [{l:.6g}, {h:.6g}]')
    if model == 'dpl':
        # derived H0, rd from posterior median
        H0m, _, _ = dpl_bg(med[:5]); rdm = rsound(ZDRAG, med[3], med[4]); rsm = rsound(ZSTAR, med[3], med[4])
        say(f'  derived H0={H0m:.3f}, rd={rdm:.3f}, rs={rsm:.3f}')
        # H0 posterior approximate from samples
        H0s = []
        for x in flat[::max(1, len(flat)//2000)]:
            H0s.append(dpl_bg(x[:5])[0])
        H0s = np.array(H0s)
        say(f'  derived H0 posterior (subsample): {np.median(H0s):.3f} [{np.percentile(H0s,16):.3f}, {np.percentile(H0s,84):.3f}]')
    with open(os.path.join(OUT, f'stageC3_{tag}_mcmc.log'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(log) + '\n')
    with open(os.path.join(OUT, f'stageC3_{tag}_mcmc_summary.json'), 'w', encoding='utf-8') as fh:
        json.dump({'model': model, 'xmap': sol.x.tolist(), 'chi2map': chi2_map,
                   'names': names, 'median': med.tolist(), 'lo16': lo16.tolist(),
                   'hi84': hi84.tolist(), 'nwalkers': nwalkers, 'nsteps': nsteps,
                   'burn': burn, 'acceptance': float(np.mean(sampler.acceptance_fraction)),
                   'wall_sec': dt, 'note': 'binned diagonal, not official Plik'},
                  fh, ensure_ascii=False, indent=2)
    say('\n[written] chain + log + summary')

if __name__ == '__main__':
    main()