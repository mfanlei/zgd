#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kappa_solver2.py — 无量纲轴对称 (R,z) 守恒有限体积求解器
=========================================================
无量纲化：
    s = r / L,   u = Φ / A,   A = sqrt(G a0 M_tot),  ρ̃ = ρ L³ / M_tot

方程变为（无任何物理常数）：
    ∇_s · (|∇_s u| ∇_s u) = 4π ρ̃ ,     ∫ ρ̃ dV = 1
远场：  u = ln s   （因为 |∇u| = 1/s，且 u 向外增大）

κ 的操作性定义：
    κ(r) = [ sqrt(M̃_enc(s)) / ( s |∂_s u| ) ]²
球对称下 |∂_s u| = sqrt(M̃)/s ⇒ κ ≡ 1（G0 判据，且与网格/初值无关）。

物理场还原： |g| = (A/L)|∇_s u| ，  g_sph = sqrt(G a0 M_enc)/r

模式：
    python3 kappa_solver2.py g0        # 球对称判据（故意用错初值）
    python3 kappa_solver2.py g1        # 盘 vs FFT 的 0.79
    python3 kappa_solver2.py g2        # 分辨率收敛
    python3 kappa_solver2.py g3        # 形状扫描
"""
import sys, time
import numpy as np

G  = 6.67430e-11
Z0 = 64.84 / 70.85
a0 = Z0 * 2.042625406e-10   # 物理基准 a0_bg（仅作文档常量；求解器为无量纲，不依赖其数值）
Msun = 1.98892e30
kpc  = 3.0856775814913673e19


# ======================================================================
class Grid:
    def __init__(self, N, h, L_kpc_unit):
        """h: 无量纲步长；L_kpc_unit: 长度单位（kpc）"""
        self.N = N; self.h = h
        self.Lu = L_kpc_unit*kpc
        self.R = (np.arange(N)+0.5)*h
        self.z = (np.arange(N)+0.5)*h
        self.Rf = np.arange(N+1)*h
        self.smax = N*h
        self.RR, self.zz = np.meshgrid(self.R, self.z, indexing='ij')
        self.w = self.RR*self.h*self.h


# ======================================================================
def solve(g, rho_t, max_picard=100, tol=1e-7, omega=0.8,
          rtol=1e-9, maxit=8000, verbose=True, init="far"):
    """
    解 ∇·(|∇u|∇u) = 4π ρ̃ ，Dirichlet 远场 u=ln s。
    离散：Σ_faces k(u_nb - u_i)/h · A = 4π ρ̃_i w_i
          ⇒ (Lu)_i = -4π ρ̃_i w_i ，其中 (Lu)_i = Σ k(u_i-u_nb)/h·A
    """
    N, h = g.N, g.h
    src = -4*np.pi*rho_t*g.w
    ubc_R = np.log(np.maximum(np.sqrt(g.smax**2+g.z**2), 1e-30))
    ubc_z = np.log(np.maximum(np.sqrt(g.R**2+g.smax**2), 1e-30))
    aR = g.Rf[-1]*h
    az = g.R*h

    # 初值
    if init == "far":
        U = np.log(np.maximum(np.sqrt(g.RR**2+g.zz**2), 1e-30)).ravel()
    elif init == "zero":
        U = np.zeros(N*N)
    elif init == "half":     # 故意错一半
        U = 0.5*np.log(np.maximum(np.sqrt(g.RR**2+g.zz**2), 1e-30)).ravel()
    else:
        U = init.copy()

    def faces(U):
        P = U.reshape(N, N)
        gR = np.zeros_like(P); gz = np.zeros_like(P)
        gR[1:-1, :] = (P[2:, :]-P[:-2, :])/(2*h)
        gR[0, :] = (P[1, :]-P[0, :])/h; gR[-1, :] = (P[-1, :]-P[-2, :])/h
        gz[:, 1:-1] = (P[:, 2:]-P[:, :-2])/(2*h)
        gz[:, 0] = (P[:, 1]-P[:, 0])/h; gz[:, -1] = (P[:, -1]-P[:, -2])/h
        kR = np.sqrt(((P[1:, :]-P[:-1, :])/h)**2 + (0.5*(gz[1:, :]+gz[:-1, :]))**2)
        kz = np.sqrt(((P[:, 1:]-P[:, :-1])/h)**2 + (0.5*(gR[:, 1:]+gR[:, :-1]))**2)
        return np.maximum(kR, 1e-30), np.maximum(kz, 1e-30)

    def Amul(v, kR, kz):
        P = v.reshape(N, N); out = np.zeros_like(P)
        fl = kR*(P[1:, :]-P[:-1, :])/h*(g.Rf[1:-1]*h)[:, None]
        out[:-1, :] -= fl; out[1:, :] += fl
        fl = kz*(P[:, 1:]-P[:, :-1])/h*az[:, None]
        out[:, :-1] -= fl; out[:, 1:] += fl
        # 齐次算子：Dirichlet 值只进 RHS，不能在这里再减一次
        out[-1, :] += kR[-1, :]*P[-1, :]/h*aR
        out[:, -1] += kz[:, -1]*P[:, -1]/h*az
        return out.ravel()

    def dg(kR, kz):
        d = np.zeros((N, N))
        d[:-1, :] += kR/h*(g.Rf[1:-1]*h)[:, None]
        d[1:, :]  += kR/h*(g.Rf[1:-1]*h)[:, None]
        d[:, :-1] += kz/h*az[:, None]
        d[:, 1:]  += kz/h*az[:, None]
        d[-1, :]  += kR[-1, :]/h*aR
        d[:, -1]  += kz[:, -1]/h*az
        return d.ravel()

    def tot_flux(U, kR=None, kz=None):
        """诊断：各半径处通量 / 4π 是否 = 1（无量纲）"""
        if kR is None: kR, kz = faces(U)
        P = U.reshape(N, N)
        gr = np.abs((P[1:, :]-P[:-1, :])/h)
        # 只做粗诊断，不追求精确
        return None

    info = {}
    for it in range(1, max_picard+1):
        kR, kz = faces(U)
        b = src.copy().reshape(N, N)
        b[-1, :] += kR[-1, :]*ubc_R/h*aR
        b[:, -1] += kz[:, -1]*ubc_z/h*az
        b = b.ravel()
        d = dg(kR, kz)
        # --- PCG ---
        x = U.copy()
        r = b - Amul(x, kR, kz)
        bnorm = np.linalg.norm(b)
        tgt = rtol*max(1.0, bnorm)
        converged = False; nit = 0
        if np.linalg.norm(r) <= tgt:
            converged = True; Un = x
        else:
            zz = r/d; p = zz.copy(); rz = r@zz
            for nit in range(1, maxit+1):
                Ap = Amul(p, kR, kz)
                den = p@Ap
                if not np.isfinite(den) or den <= 0:
                    break
                al = rz/den; x = x+al*p; r = r-al*Ap
                if np.linalg.norm(r) <= tgt:
                    converged = True; break
                zz = r/d; rzn = r@zz
                if rzn <= 0 or not np.isfinite(rzn): break
                p = zz+(rzn/rz)*p; rz = rzn
            Un = x
        step = Un-U
        U = U+omega*step
        rel = np.max(np.abs(step))/max(1.0, np.max(np.abs(U)))
        if verbose and (it <= 3 or it % 10 == 0):
            print(f"    Picard {it:3d} CG={nit:5d} conv={converged} rel={rel:.2e}")
        if rel < tol and converged:
            break
    info.update(picard=it, cg=nit, converged=converged, rel=rel)
    if verbose:
        print(f"    -> Picard={it} CG={nit} 收敛={converged} rel={rel:.2e}")
    return U, info


# ======================================================================
def Menc_tilde(g, rho_t, s_q):
    """全球（含 z<0 镜像）包围质量分数。半空间积分 ×2。"""
    r = np.sqrt(g.RR**2+g.zz**2)
    m = r <= s_q
    return 2.0*float(np.sum(rho_t[m]*2*np.pi*g.RR[m]*g.h*g.h))


def kappa_at(g, U, rho_t, s_q):
    i = int(round(s_q/g.h-0.5)); i = min(max(i, 1), g.N-2)
    P = U.reshape(g.N, g.N)
    duds = (P[i+1, 0]-P[i-1, 0])/(2*g.h)
    Mt = Menc_tilde(g, rho_t, s_q)
    kappa = (np.sqrt(max(Mt, 1e-30))/(s_q*abs(duds)))**2
    return dict(s=s_q, duds=abs(duds), Mt=Mt, kappa=kappa, g_eff=1/np.sqrt(kappa))


def flux_check(g, U):
    """沿 z=0 平面各 R 处：s|∂_s u|/sqrt(M̃_enc) 应 → 1（球对称）/ 反映 κ"""
    P = U.reshape(g.N, g.N)
    out = []
    for i in (5, 10, 20, 40, g.N//2, g.N-20):
        if i < 1 or i > g.N-2: continue
        du = (P[i+1, 0]-P[i-1, 0])/(2*g.h)
        out.append((g.R[i], abs(du)))
    return out


# ======================================================================
def make_sphere(g, M_tilde=1.0, s_s=1.0):
    r = np.sqrt(g.RR**2+g.zz**2)
    rho = M_tilde/((2*np.pi)**1.5*s_s**3)*np.exp(-r**2/(2*s_s**2))
    rho *= 0.5/np.sum(rho*2*np.pi*g.RR*g.h*g.h)   # 半空间=0.5 -> 全球=1
    return rho


def make_disk(g, zd_over_Rd, Mb_frac=0.0, Rd_over_unit=1.0, s_b=1.0/3.0):
    """
    单位长度 = R_d。R_d_over_unit=1 表示长度单位取 R_d。
    盘：(1/(2π q)) exp(-sR) exp(-|sz|/q)，q=z_d/R_d
    """
    q = zd_over_Rd
    rho = (1-Mb_frac)/(2*np.pi*q)*np.exp(-g.RR)*np.exp(-np.abs(g.zz)/q)
    if Mb_frac > 0:
        r = np.sqrt(g.RR**2+g.zz**2)
        rho += Mb_frac/((2*np.pi)**1.5*s_b**3)*np.exp(-r**2/(2*s_b**2))
    rho *= 0.5/np.sum(rho*2*np.pi*g.RR*g.h*g.h)   # 半空间=0.5 -> 全球=1
    return rho


# ======================================================================
def g0():
    print("="*76)
    print("G0  球对称判据：κ 必须 = 1（故意用错初值，确保求解器真的在解）")
    print("="*76)
    for init in ("far", "half", "zero"):
        g = Grid(160, 0.05, 3.0)      # 长度单位 3 kpc, 盒子 24 kpc
        rho = make_sphere(g, 1.0, 1.0)   # s_s = 1 = 3 kpc
        t0 = time.time()
        U, info = solve(g, rho, init=init, verbose=False)
        dt = time.time()-t0
        ks = [kappa_at(g, U, rho, s)['kappa'] for s in (1.5, 2.0, 3.0, 4.0, 5.0)]
        ks = np.array(ks)
        print(f"  init={init:<5} Picard={info['picard']:3d} CG={info['cg']:5d} "
              f"conv={info['converged']}  {dt:5.1f}s")
        print(f"    κ = {' '.join(f'{x:.4f}' for x in ks)}   "
              f"中位={np.median(ks):.4f}  最大偏离={np.max(np.abs(ks-1)):.2e}")
    print()
    print("  判据：三种初值应收敛到同一 κ≈1。若 'zero' 也给 1，说明求解器独立有效。")


def g1(N=200, h=0.10, q=1/6):
    print("="*76)
    print("G1  盘模型：与 FFT 的 0.79 / 数据拟合 0.7705 对照")
    print("="*76)
    g = Grid(N, h, 3.0)                 # 长度单位 R_d = 3 kpc
    rho = make_disk(g, q, Mb_frac=0.2, s_b=1/3)
    print(f"  网格 {N}x{N}, h={h} (={h*3:.3f} kpc), 盒子 {N*h*3:.0f} kpc")
    print(f"  z_d/R_d = {q:.4f}  ->  z_d/h = {q/h:.2f} 格")
    t0 = time.time(); U, info = solve(g, rho, verbose=True); dt = time.time()-t0
    print(f"  完成 {dt:.1f}s  Picard={info['picard']} CG={info['cg']} conv={info['converged']}")
    print()
    print(f"  {'r/R_d':>7}{'r[kpc]':>9}{'M_enc':>10}{'κ':>9}{'g_eff':>9}")
    out = []
    for s in (1.0, 1.7, 2.7, 3.3, 4.0, 5.0, 6.7):
        d = kappa_at(g, U, rho, s)
        out.append(d)
        print(f"  {s:7.2f}{s*3:9.1f}{d['Mt']:10.4f}{d['kappa']:9.4f}{d['g_eff']:9.4f}")
    print()
    print(f"  FFT 旧结果 (r=15 kpc, 即 r/R_d=5): g_eff = 0.79 -> κ = {1/0.79**2:.3f}")
    print(f"  数据拟合                          : κ = 1.685 -> g_eff = 0.7705")
    return out


def g2():
    print("="*76)
    print("G2  分辨率收敛（r = 15 kpc = 5 R_d）")
    print("="*76)
    res = []
    for N, h in ((80, 0.25), (120, 0.167), (160, 0.125), (200, 0.10), (280, 0.0714)):
        g = Grid(N, h, 3.0)
        rho = make_disk(g, 1/6, Mb_frac=0.2, s_b=1/3)
        t0 = time.time(); U, info = solve(g, rho, verbose=False); dt = time.time()-t0
        d = kappa_at(g, U, rho, 5.0)
        res.append((h, q_, d['kappa'], d['g_eff'], info['converged'], dt))
        print(f"  N={N:4d} h={h:.4f} z_d/h={(1/6)/h:5.2f}  κ={d['kappa']:.4f} "
              f"g_eff={d['g_eff']:.4f} conv={info['converged']} {dt:5.1f}s")
    print()
    print(f"  {'h':>8}{'z_d/h':>7}{'κ':>9}{'g_eff':>9}")
    for h, q_, k, ge, cv, dt in res:
        print(f"  {h:8.4f}{q_/h:7.2f}{k:9.4f}{ge:9.4f}")
    ok = [r for r in res if r[4]]
    if len(ok) >= 2:
        h1, _, k1, _, _, _ = ok[-2]; h2, _, k2, _, _, _ = ok[-1]
        ext = k2+(k2-k1)*h2/(h1-h2)
        print(f"\n  Richardson(h→0): κ={ext:.4f}  g_eff={1/np.sqrt(abs(ext)):.4f}")
    return res


def g3():
    print("="*76)
    print("G3  形状扫描：κ(z_d/R_d, r/R_d)   [总质量已被无量纲化消掉]")
    print("="*76)
    print(f"  {'z_d/R_d':>9}{'r/R_d':>8}{'κ':>9}{'g_eff':>9}{'conv':>7}")
    rows = []
    for q in (0.10, 0.167, 0.25, 0.35):
        for s in (2.0, 3.3, 5.0):
            h = min(0.12, q/1.4)
            N = int(max(6.7/h, 60))
            N = min(N, 280)
            g = Grid(N, h, 3.0)
            rho = make_disk(g, q, Mb_frac=0.2, s_b=1/3)
            U, info = solve(g, rho, verbose=False)
            d = kappa_at(g, U, rho, s)
            rows.append((q, s, d['kappa'], d['g_eff'], info['converged']))
            print(f"  {q:9.3f}{s:8.2f}{d['kappa']:9.4f}{d['g_eff']:9.4f}"
                  f"{str(info['converged']):>7}")
    return rows


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "g0"
    if m == "g0": g0()
    elif m == "g1": g1()
    elif m == "g2": g2()
    elif m == "g3": g3()
    else: print("未知:", m)