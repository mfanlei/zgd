#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
channel_decomp_v2.py — 逐次剥离（数据驱动剖面版）
====================================================================
动机：给"多通道叠加"一个可验证的单场版本。不假设 kappa/sigma，
      而是逐级解 3-Laplace，把每个通道的贡献量出来。

分解定义（探针 s_q = R_last/R_d）：
    g_enc(full) = g_enc(star) × R_bulge × R_gas
    R_bulge = g_enc(star+bulge) / g_enc(star)
    R_gas   = g_enc(full)       / g_enc(star+bulge)
每级各自归一化到总质量 1 ⇒ 因子纯由形状决定，与质量标定无关。

剖面来源（尽量不假设形状）：
    Σ_star = ML_d · SBdisk(R)          直接用观测面亮度
    Σ_gas  = dM_gas/dR / (2πR)，       M_gas = Vgas²R/G（与论文 V_bar 同口径）
    核球   = 球状高斯，σ_b 由 ln SBbul vs R² 拟合
    R_last 之外按最外 4 点局域标长指数外延，截到 2.0 R_last

垂直结构（数据不含，显式假设）：
    星盘 q_star = 1/6 R_d ；气盘 q_gas = 0.4 R_d ；核球球状

网格：box = max(2.6 s_q, 10) R_d，N = 260
      样本窗口 2.5 ≤ s_q ≤ 8 ⇒ h ≤ 0.08，薄盘跨 ≥2 格

用法：python channel_decomp_v2.py [limit]
增量写 channel_decomp_v2.json，可中断续跑。
"""
import os
import sys
import json
import time
import numpy as np
import kappa_solver2 as ks

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'channel_decomp_v2.json')
ML_D, ML_B = 0.5, 0.7
Q_STAR = 1/6
Q_GAS = 0.4
N_GRID = 260
SQ_LO, SQ_HI = 2.5, 8.0


def load():
    """返回 (ID, R, Vobs, Vgas, Vdisk, Vbul, SBdisk, SBbul)"""
    rows = []
    p = os.path.join(HERE, 'MassModels_Lelli2016c.mrt.txt')
    for ln in open(p, encoding='utf-8', errors='ignore'):
        if len(ln) < 60 or not ln[12:18].strip():
            continue
        try:
            R = float(ln[19:25]); Vo = float(ln[26:32])
            Vg = float(ln[39:45]); Vd = float(ln[46:52])
            Vb = float(ln[53:59]); SBd = float(ln[60:67])
            SBb = float(ln[68:76])
        except ValueError:
            continue
        rows.append((ln[0:11].strip(), R, Vo, Vg, Vd, Vb, SBd, SBb))
    return rows


def outer_scale(R, S):
    m = S > 0
    if m.sum() < 2:
        return None
    Rr, Sr = R[m], S[m]
    k = min(4, len(Rr))
    sl = np.polyfit(Rr[-k:], np.log(Sr[-k:]), 1)[0]
    if sl >= -1e-6:
        return None
    return -1.0/sl


def extend(R, S, Rgrid, Rcap):
    """内部对数插值，外部指数外延到 Rcap"""
    out = np.zeros_like(Rgrid)
    m = S > 0
    if m.sum() < 2:
        return out
    Rr, Sr = R[m], S[m]
    inner = Rgrid <= Rr[-1]
    out[inner] = np.exp(np.interp(Rgrid[inner], Rr, np.log(Sr),
                                  left=np.log(Sr[0])))
    sc = outer_scale(R, S) or 0.3*Rr[-1]
    ext = (Rgrid > Rr[-1]) & (Rgrid <= Rcap)
    out[ext] = Sr[-1]*np.exp(-(Rgrid[ext]-Rr[-1])/sc)
    return out


def sigma_gas(R, Vg):
    Mg = Vg*np.abs(Vg)*R
    Mg = np.maximum.accumulate(Mg)
    dM = np.gradient(Mg, R)
    return np.maximum(dM, 0.0)/(2*np.pi*np.maximum(R, 1e-9))


def fit_sigma_b(R, SB):
    m = SB > 0
    if m.sum() < 3:
        return None
    sl = np.polyfit(R[m]**2, np.log(SB[m]), 1)[0]
    if sl >= -1e-9:
        return None
    return float(np.sqrt(-1.0/(2*sl)))


def components(g, R, SBd, SBb, Vg, Rlast, s_b, use_b, use_g):
    """返回三成分的 3D 密度（未归一化，各自半空间积分=0.5×该成分质量）"""
    Rcap = 2.0*Rlast
    Sstar = extend(R, ML_D*SBd, g.R, Rcap)
    vert_s = np.exp(-np.abs(g.zz)/Q_STAR)/(2*Q_STAR)
    rho_s = Sstar[:, None]*vert_s

    if use_g:
        Sgas = extend(R, sigma_gas(R, Vg), g.R, Rcap)
        vert_g = np.exp(-np.abs(g.zz)/Q_GAS)/(2*Q_GAS)
        rho_g = Sgas[:, None]*vert_g
    else:
        rho_g = np.zeros_like(rho_s)

    if use_b and s_b:
        r = np.sqrt(g.RR**2+g.zz**2)
        rho_b = np.exp(-r**2/(2*s_b**2))/((2*np.pi)**1.5*s_b**3)
        # 标定核球质量：用 R_last 处 ML_B·Vb²R/G 与星盘质量之比
        rho_b *= 1.0
    else:
        rho_b = np.zeros_like(rho_s)

    def mass(rho):
        return float(np.sum(rho*2*np.pi*g.RR*g.h*g.h))
    return rho_s, rho_b, rho_g, (mass(rho_s), mass(rho_b), mass(rho_g))


def stage(g, parts, weights):
    rho = sum(w*p for w, p in zip(weights, parts))
    tot = np.sum(rho*2*np.pi*g.RR*g.h*g.h)
    if tot <= 0:
        return None
    return rho*0.5/tot


def run_galaxy(s_q, R, SBd, SBb, Vg, Vd, Vb, Rlast, s_b, use_b, use_g):
    need = max(2.6*s_q, 10.0)
    h = need/N_GRID
    g = ks.Grid(N_GRID, h, 3.0)
    rs, rb, rg, ms = components(g, R, SBd, SBb, Vg, Rlast, s_b, use_b, use_g)
    # 用观测质量比标定核球与气体相对星盘的权重
    Md = ML_D*Vd[-1]**2*Rlast
    Mb = ML_B*Vb[-1]**2*Rlast if use_b else 0.0
    Mg = Vg[-1]**2*Rlast if use_g else 0.0
    if ms[0] <= 0:
        return None
    wb = (Mb/Md)*(ms[0]/ms[1]) if (use_b and ms[1] > 0) else 0.0
    wg = (Mg/Md)*(ms[0]/ms[2]) if (use_g and ms[2] > 0) else 0.0
    out = {}
    for key, w in (('A', (1.0, 0.0, 0.0)),
                   ('B', (1.0, wb, 0.0)),
                   ('C', (1.0, wb, wg))):
        if key == 'B' and not use_b:
            out['B'] = out['A']; continue
        rho = stage(g, (rs, rb, rg), w)
        if rho is None:
            return None
        U, info = ks.solve(g, rho, verbose=False)
        d = ks.kappa_at(g, U, rho, s_q)
        out[key] = dict(g_enc=float(d['g_eff']), Menc=float(d['Mt']),
                        conv=bool(info['converged']))
    out['h'] = float(h)
    out['frac'] = dict(star=float(1/(1+Mb/Md+Mg/Md)),
                       bul=float((Mb/Md)/(1+Mb/Md+Mg/Md)),
                       gas=float((Mg/Md)/(1+Mb/Md+Mg/Md)))
    return out


def main():
    rows = load()
    ids = sorted(set(r[0] for r in rows))
    cache = json.load(open(OUT)) if os.path.exists(OUT) else {}
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else 10**9
    t0 = time.time(); done = 0
    for gi in ids:
        if len(cache) >= lim:
            break
        if gi in cache:
            continue
        sub = sorted([r for r in rows if r[0] == gi], key=lambda r: r[1])
        R = np.array([r[1] for r in sub]); Vg = np.array([r[3] for r in sub])
        Vd = np.array([r[4] for r in sub]); Vb = np.array([r[5] for r in sub])
        SBd = np.array([r[6] for r in sub]); SBb = np.array([r[7] for r in sub])
        if len(R) < 5 or (SBd > 0).sum() < 3:
            continue
        sl = np.polyfit(R[SBd > 0], np.log(SBd[SBd > 0]), 1)[0]
        if sl >= -1e-6:
            continue
        Rd = -1.0/sl
        Rlast = R[-1]; s_q = Rlast/Rd
        if not (SQ_LO <= s_q <= SQ_HI):
            continue
        Md = ML_D*Vd[-1]**2*Rlast; Mb = ML_B*Vb[-1]**2*Rlast
        Mg = Vg[-1]**2*Rlast; Mt = Md+Mb+Mg
        if Mt <= 0 or Md <= 0:
            continue
        s_b = fit_sigma_b(R, SBb)
        use_b = bool(Mb/Mt > 0.01 and s_b is not None)
        use_g = bool(Mg/Mt > 0.01 and (Vg > 0).sum() >= 4)
        res = run_galaxy(s_q, R, SBd, SBb, Vg, Vd, Vb, Rlast, s_b, use_b, use_g)
        if res is None:
            continue
        rec = dict(Rd=float(Rd), Rlast=float(Rlast), s_q=float(s_q),
                   s_b=s_b, use_b=use_b, use_g=use_g,
                   f_star_obs=float(Md/Mt), f_bul_obs=float(Mb/Mt),
                   f_gas_obs=float(Mg/Mt), **res)
        rec['R_bulge'] = float(rec['B']['g_enc']/rec['A']['g_enc'])
        rec['R_gas'] = float(rec['C']['g_enc']/rec['B']['g_enc'])
        cache[gi] = rec
        done += 1
        if done % 5 == 0:
            json.dump(cache, open(OUT, 'w'), indent=1)
            print(f"[{len(cache)}] {gi} s_q={s_q:.2f} h={rec['h']:.4f} "
                  f"g_enc={rec['C']['g_enc']:.4f} Rb={rec['R_bulge']:.4f} "
                  f"Rg={rec['R_gas']:.4f} {time.time()-t0:.0f}s", flush=True)
    json.dump(cache, open(OUT, 'w'), indent=1)
    print(f"DONE {len(cache)} galaxies {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()