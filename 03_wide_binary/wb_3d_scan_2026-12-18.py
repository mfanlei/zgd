#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wb_3d_scan_2026-12-18.py — 三维 p=3 双体求解：收敛检验与取向扫描
==================================================================
求解与符号约定同 wb_3d_solver_2026-12-18.py：
    g_geo = -grad phi,
    div(|grad phi| grad phi) = 4*pi*G*a0*rho,
    phi_ext = -E z (外场 +z), 无量纲 lambda=sqrt(G M a0)/E.

模式：
  converge : 固定 L=8, sigma=0.4，比较 N=49/65/81 的单源与双源（平行/垂直）
  sigma    : 固定 N=65, L=8，比较 sigma=0.3/0.4/0.5
  scan     : 固定选定网格，扫描静态双源夹角 theta=0..90，并做圆轨道相位平均

用法：python wb_3d_scan_2026-12-18.py mode
"""
import sys
import time
import numpy as np
from scipy.fft import dstn, idstn
from scipy.interpolate import RegularGridInterpolator

G = 6.67430e-11
c = 2.99792458e8
Msun = 1.98892e30
Rp = 4.4e26
a0 = c * c / Rp
E_env = 2.325857e-10
Mbin = 2.0 * Msun
lam_phys = np.sqrt(G * Mbin * a0) / E_env
kau = 1000.0 * 1.495978707e11
a0_over_E = a0 / E_env

class Solver3D:
    def __init__(self, N=65, L=8.0, sigma=0.4, omega=0.25, maxit=600, tol_rel=1e-5):
        self.N, self.L, self.sigma, self.omega, self.maxit = N, L, sigma, omega, maxit
        self.tol_rel = tol_rel
        self.last_iter = None
        self.last_relres = None
        self.h = 2.0 * L / (N + 1)
        self.xs = -L + (np.arange(N) + 1) * self.h
        self.X, self.Y, self.Z = np.meshgrid(self.xs, self.xs, self.xs, indexing='ij')
        k = np.arange(1, N + 1)
        lam1 = -4.0 / self.h**2 * np.sin(np.pi * k / (2 * (N + 1)))**2
        self.lam3 = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]
        self.M = N + 2
        xf = -L + np.arange(self.M) * self.h
        self.xf = xf
        Xf, Yf, Zf = np.meshgrid(xf, xf, xf, indexing='ij')
        self.bnd = ((Xf == xf[0]) | (Xf == xf[-1]) |
                    (Yf == xf[0]) | (Yf == xf[-1]) |
                    (Zf == xf[0]) | (Zf == xf[-1]))
        self.bphi = -Zf[self.bnd]

    def poisson(self, rhs):
        fhat = dstn(rhs, type=1, axes=(0, 1, 2), norm='ortho')
        return idstn(fhat / self.lam3, type=1, axes=(0, 1, 2), norm='ortho')

    def blob_weights(self, center):
        """Gaussian sampled on grid, with discrete centroid corrected to center."""
        target = np.array(center, dtype=float)
        c = target.copy()
        for _ in range(4):
            r2 = (self.X - c[0])**2 + (self.Y - c[1])**2 + (self.Z - c[2])**2
            g = np.exp(-r2 / (2.0 * self.sigma**2))
            gs = np.sum(g)
            g /= gs
            cen = np.array([np.sum(g * self.X), np.sum(g * self.Y), np.sum(g * self.Z)])
            if np.max(np.abs(cen - target)) < 1e-10:
                break
            c += (target - cen)
        return g

    def source(self, positions, weights):
        rho = np.zeros((self.N, self.N, self.N))
        for pos, w in zip(positions, weights):
            g = self.blob_weights(pos)
            rho += w * g / self.h**3
        return rho

    def div_flux(self, phi):
        N, M, h = self.N, self.M, self.h
        pf = np.empty((M, M, M))
        pf[1:-1, 1:-1, 1:-1] = phi
        pf[self.bnd] = self.bphi
        gx = np.gradient(pf, h, axis=0, edge_order=1)
        gy = np.gradient(pf, h, axis=1, edge_order=1)
        gz = np.gradient(pf, h, axis=2, edge_order=1)
        gn = (pf[1:, :, :] - pf[:-1, :, :]) / h
        gyf = 0.5 * (gy[1:, :, :] + gy[:-1, :, :])
        gzf = 0.5 * (gz[1:, :, :] + gz[:-1, :, :])
        Fx = np.sqrt(gn**2 + gyf**2 + gzf**2) * gn
        gn = (pf[:, 1:, :] - pf[:, :-1, :]) / h
        gxf = 0.5 * (gx[:, 1:, :] + gx[:, :-1, :])
        gzf = 0.5 * (gz[:, 1:, :] + gz[:, :-1, :])
        Fy = np.sqrt(gn**2 + gxf**2 + gzf**2) * gn
        gn = (pf[:, :, 1:] - pf[:, :, :-1]) / h
        gxf = 0.5 * (gx[:, :, 1:] + gx[:, :, :-1])
        gyf = 0.5 * (gy[:, :, 1:] + gy[:, :, :-1])
        Fz = np.sqrt(gn**2 + gxf**2 + gyf**2) * gn
        return ((Fx[1:M-1, 1:M-1, 1:M-1] - Fx[0:M-2, 1:M-1, 1:M-1]) / h
                + (Fy[1:M-1, 1:M-1, 1:M-1] - Fy[1:M-1, 0:M-2, 1:M-1]) / h
                + (Fz[1:M-1, 1:M-1, 1:M-1] - Fz[1:M-1, 1:M-1, 0:M-2]) / h)

    def lap7(self, a):
        out = -6.0 * a
        out[1:, :, :] += a[:-1, :, :]
        out[:-1, :, :] += a[1:, :, :]
        out[:, 1:, :] += a[:, :-1, :]
        out[:, :-1, :] += a[:, 1:, :]
        out[:, :, 1:] += a[:, :, :-1]
        out[:, :, :-1] += a[:, :, 1:]
        return out / self.h**2

    def solve(self, positions, weights):
        rho = self.source(positions, weights)
        peak = 4.0 * np.pi * np.max(np.abs(rho))
        psi = np.zeros((self.N, self.N, self.N))
        res = np.inf
        it = 0
        for it in range(1, self.maxit + 1):
            phi = -self.Z + psi
            R = 4.0 * np.pi * rho - (self.div_flux(phi) - self.lap7(psi))
            psi = (1.0 - self.omega) * psi + self.omega * self.poisson(R)
            if it % 20 == 0:
                res = np.max(np.abs(self.div_flux(-self.Z + psi) - 4.0 * np.pi * rho))
                if res / peak < self.tol_rel:
                    break
        res = np.max(np.abs(self.div_flux(-self.Z + psi) - 4.0 * np.pi * rho))
        self.last_iter = it
        self.last_relres = res / peak
        pf = np.empty((self.M, self.M, self.M))
        pf[1:-1, 1:-1, 1:-1] = -self.Z + psi
        pf[self.bnd] = self.bphi
        gx = -np.gradient(pf, self.h, axis=0, edge_order=1)
        gy = -np.gradient(pf, self.h, axis=1, edge_order=1)
        gz = -np.gradient(pf, self.h, axis=2, edge_order=1)
        interp = [RegularGridInterpolator((self.xf, self.xf, self.xf), arr,
                                          method='cubic', bounds_error=False, fill_value=None)
                  for arr in (gx, gy, gz)]
        gint = (gx[1:-1, 1:-1, 1:-1], gy[1:-1, 1:-1, 1:-1], gz[1:-1, 1:-1, 1:-1])
        return interp, res, gint

    def source_force(self, gint, positions, weights):
        """Net acceleration of each extended source blob: <g>_rho_i."""
        out = []
        for pos in positions:
            dens = self.blob_weights(pos)
            out.append(np.array([np.sum(dens * gi) for gi in gint]))
        return np.array(out)

    def field(self, interp, point):
        p = np.array(point, dtype=float).reshape(1, 3)
        return np.array([f(p)[0] for f in interp])

    def single_case(self):
        interp, res, gint = self.solve([(0, 0, 0)], [1.0])
        out = {'res': res}
        f0 = self.source_force(gint, [(0, 0, 0)], [1.0])[0]
        out['center_dev'] = np.linalg.norm(f0 - np.array([0, 0, 1.0]))
        for name, pt in [('x3', (3.0, 0, 0)), ('z3p', (0, 0, 3.0)), ('z3m', (0, 0, -3.0))]:
            g = self.field(interp, pt)
            r = np.array(pt); rn = np.linalg.norm(r); rh = r / rn
            u = g - np.array([0, 0, 1.0])
            out[name] = -np.dot(u, rh) * rn**2
        # off-grid source test
        c = (0.5, 0.5, 0.5)
        intp2, res2, gint2 = self.solve([c], [1.0])
        f2 = self.source_force(gint2, [c], [1.0])[0]
        out['offgrid_dev'] = np.linalg.norm(f2 - np.array([0, 0, 1.0]))
        out['offgrid_res'] = res2
        return out

    def pair_case(self, theta_deg, s=2.0):
        th = np.deg2rad(theta_deg)
        # separation along direction (sin theta, 0, cos theta) relative E=z
        d = 0.5 * s * np.array([np.sin(th), 0.0, np.cos(th)])
        p1, p2 = d, -d
        interp, res, gint = self.solve([p1, p2], [0.5, 0.5])
        forces = self.source_force(gint, [p1, p2], [0.5, 0.5])
        g1, g2 = forces[0], forces[1]
        rhat = (p2 - p1) / np.linalg.norm(p2 - p1)
        dg = g2 - g1
        dot = np.dot(dg, rhat)
        C = -dot * s**2
        gamma_bare = 1.0 + C * a0_over_E
        return dict(theta=theta_deg, C=C, gamma=gamma_bare, dot=dot, res=res,
                    g1=g1, g2=g2)

def run_converge():
    print("=" * 96)
    print("MODE converge: L=8, sigma=0.4, N=49/65/81")
    print("=" * 96)
    for N in (49, 65, 81):
        t0 = time.time()
        S = Solver3D(N=N, L=8.0, sigma=0.4, maxit=260)
        sc = S.single_case()
        par = S.pair_case(0.0)
        perp = S.pair_case(90.0)
        print(f"N={N:3d} h={S.h:.4f} single: res={sc['res']:.1e} "
              f"Cx3={sc['x3']:.3f} Cz+={sc['z3p']:.3f} Cz-={sc['z3m']:.3f} "
              f"center_dev={sc['center_dev']:.2e} offgrid_dev={sc['offgrid_dev']:.2e}")
        print(f"          pair: par C={par['C']:.4f} g={par['gamma']:.4f} res={par['res']:.1e}; "
              f"perp C={perp['C']:.4f} g={perp['gamma']:.4f} res={perp['res']:.1e}; "
              f"time={time.time()-t0:.1f}s")

def run_sigma():
    print("=" * 96)
    print("MODE sigma: N=65, L=8, sigma=0.3/0.4/0.5")
    print("=" * 96)
    for sig in (0.3, 0.4, 0.5):
        t0 = time.time()
        S = Solver3D(N=65, L=8.0, sigma=sig, maxit=260)
        sc = S.single_case()
        par = S.pair_case(0.0)
        perp = S.pair_case(90.0)
        print(f"sigma={sig:.1f} single res={sc['res']:.1e} Cx3={sc['x3']:.3f} "
              f"Cz+={sc['z3p']:.3f} Cz-={sc['z3m']:.3f} center_dev={sc['center_dev']:.2e} offgrid_dev={sc['offgrid_dev']:.2e}")
        print(f"          pair par C={par['C']:.4f} g={par['gamma']:.4f}; "
              f"perp C={perp['C']:.4f} g={perp['gamma']:.4f}; time={time.time()-t0:.1f}s")

def run_scan(N=97, L=8.0, sigma=0.30, thetas=None):
    if thetas is None:
        thetas = np.arange(0.0, 90.1, 15.0)
    print("=" * 96)
    print(f"MODE scan: N={N}, L={L}, sigma={sigma}; theta=0..90")
    print("=" * 96)
    S = Solver3D(N=N, L=L, sigma=sigma, maxit=260)
    rows = []
    for th in thetas:
        r = S.pair_case(th, s=2.0)
        rows.append(r)
        print(f"theta={th:5.1f}  C={r['C']:.5f}  gamma_bare={r['gamma']:.5f}  "
              f"res={r['res']:.1e}")
    # circular orbit phase average: cos(theta)=sin(beta)*cos(phi)
    th_arr = np.array([r['theta'] for r in rows])
    C_arr = np.array([r['C'] for r in rows])
    # symmetric C(theta)=C(180-theta) for equal masses; extend to 180
    th_ext = np.concatenate([th_arr, 180.0 - th_arr[::-1][1:]])
    C_ext = np.concatenate([C_arr, C_arr[::-1][1:]])
    order = np.argsort(th_ext)
    th_ext, C_ext = th_ext[order], C_ext[order]
    print("\n圆轨道相位平均（用 C(theta) 插值）")
    for beta_deg in (0, 30, 45, 60, 90):
        b = np.deg2rad(beta_deg)
        phis = np.linspace(0, 2*np.pi, 721)
        cth = np.clip(np.sin(b)*np.cos(phis), -1, 1)
        th = np.degrees(np.arccos(cth))
        Cphi = np.interp(th, th_ext, C_ext)
        Cbar = np.mean(Cphi)
        gam = 1.0 + Cbar * a0_over_E
        print(f"  beta={beta_deg:3d} deg: Cbar={Cbar:.5f}, gamma_bare={gam:.5f}")


def run_sscan(N=97, L=8.0, sigma=0.30):
    print("=" * 96)
    print(f"MODE sscan: N={N}, L={L}, sigma={sigma}; s=1..5 lambda")
    print("=" * 96)
    S = Solver3D(N=N, L=L, sigma=sigma, maxit=260)
    for ss in (1.0, 1.5, 2.0, 3.0, 4.0, 5.0):
        par = S.pair_case(0.0, s=ss)
        perp = S.pair_case(90.0, s=ss)
        print(f"s={ss:4.1f} lam  par C={par['C']:.5f} gamma={par['gamma']:.5f} (res {par['res']:.1e}) | "
              f"perp C={perp['C']:.5f} gamma={perp['gamma']:.5f} (res {perp['res']:.1e})", flush=True)

if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'converge'
    if mode == 'converge':
        run_converge()
    elif mode == 'sigma':
        run_sigma()
    elif mode == 'scan':
        run_scan()
    elif mode == 'sscan':
        run_sscan()
    else:
        raise SystemExit(f"unknown mode {mode}")