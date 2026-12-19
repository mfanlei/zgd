#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wb_3d_solver_2026-12-18.py — 三维 p=3 双体求解原型（方向约定自检）
==================================================================
约定（见 宽双星三维求解_方向约定与预登记_2026-12-18.md）：
    phi 为势，物理几何加速度 g_geo = -grad phi，
    div(|grad phi| grad phi) = 4*pi*G*a0*rho.
无量纲化：lambda = sqrt(G M a0)/E，phi = E*lambda*tilde_phi，
外场沿 +z、大小 E => tilde_phi_ext = -z.
离散：节点网格（边界 φ=-z 固定），DST-I 求 Dirichlet Poisson 预条件，
      固定点 PIcard 迭代至通量散度残差。

当前只做三条符号自检：
  S3 纯外场：φ=-z 精确，g=+e_z；
  S1 单源：扰动 u=g-e_z 应指向源（u·r<0）；
  S2 双源：等质量两源相对几何加速度应沿 -r（吸引方向）。

用法：python wb_3d_solver_2026-12-18.py
"""
import numpy as np
from scipy.fft import dstn, idstn
from scipy.interpolate import RegularGridInterpolator

# ---------- grid / constants ----------
N = 65
h = 0.25
L = (N + 1) * h / 2.0
xs = -L + (np.arange(N) + 1) * h
X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")

# physical constants for mapping
G = 6.67430e-11
c = 2.99792458e8
Msun = 1.98892e30
Rp = 4.4e26
a0 = c * c / Rp
E_env = 2.325857e-10
Mbin = 2.0 * Msun
lam_phys = np.sqrt(G * Mbin * a0) / E_env
kau = 1000.0 * 1.495978707e11

# DST-I eigenvalues for interior N^3 Dirichlet Poisson
k = np.arange(1, N + 1)
lam1 = -4.0 / h**2 * np.sin(np.pi * k / (2 * (N + 1)))**2
lam3 = lam1[:, None, None] + lam1[None, :, None] + lam1[None, None, :]

# full-grid coords and boundary mask for flux evaluation
M = N + 2
xf = -L + np.arange(M) * h
Xf, Yf, Zf = np.meshgrid(xf, xf, xf, indexing="ij")
bnd_mask = ((Xf == xf[0]) | (Xf == xf[-1]) |
            (Yf == xf[0]) | (Yf == xf[-1]) |
            (Zf == xf[0]) | (Zf == xf[-1]))
boundary_phi = -Zf[bnd_mask]

def poisson_dirichlet(rhs):
    fhat = dstn(rhs, type=1, axes=(0, 1, 2), norm="ortho")
    return idstn(fhat / lam3, type=1, axes=(0, 1, 2), norm="ortho")

def source_density(positions, weights, sigma):
    rho = np.zeros((N, N, N))
    for (x0, y0, z0), w in zip(positions, weights):
        r2 = (X - x0)**2 + (Y - y0)**2 + (Z - z0)**2
        g = np.exp(-r2 / (2.0 * sigma**2))
        g /= np.sum(g) * h**3
        rho += w * g
    return rho

def div_flux(phi):
    pf = np.empty((M, M, M))
    pf[1:-1, 1:-1, 1:-1] = phi
    pf[bnd_mask] = boundary_phi
    gx = np.gradient(pf, h, axis=0, edge_order=1)
    gy = np.gradient(pf, h, axis=1, edge_order=1)
    gz = np.gradient(pf, h, axis=2, edge_order=1)
    # x faces
    gn = (pf[1:, :, :] - pf[:-1, :, :]) / h
    gyf = 0.5 * (gy[1:, :, :] + gy[:-1, :, :])
    gzf = 0.5 * (gz[1:, :, :] + gz[:-1, :, :])
    Fx = np.sqrt(gn**2 + gyf**2 + gzf**2) * gn
    # y faces
    gn = (pf[:, 1:, :] - pf[:, :-1, :]) / h
    gxf = 0.5 * (gx[:, 1:, :] + gx[:, :-1, :])
    gzf = 0.5 * (gz[:, 1:, :] + gz[:, :-1, :])
    Fy = np.sqrt(gn**2 + gxf**2 + gzf**2) * gn
    # z faces
    gn = (pf[:, :, 1:] - pf[:, :, :-1]) / h
    gxf = 0.5 * (gx[:, :, 1:] + gx[:, :, :-1])
    gyf = 0.5 * (gy[:, :, 1:] + gy[:, :, :-1])
    Fz = np.sqrt(gn**2 + gxf**2 + gyf**2) * gn
    return ((Fx[1:M-1, 1:M-1, 1:M-1] - Fx[0:M-2, 1:M-1, 1:M-1]) / h
            + (Fy[1:M-1, 1:M-1, 1:M-1] - Fy[1:M-1, 0:M-2, 1:M-1]) / h
            + (Fz[1:M-1, 1:M-1, 1:M-1] - Fz[1:M-1, 1:M-1, 0:M-2]) / h)

def lap7(a):
    out = -6.0 * a
    out[1:, :, :] += a[:-1, :, :]
    out[:-1, :, :] += a[1:, :, :]
    out[:, 1:, :] += a[:, :-1, :]
    out[:, :-1, :] += a[:, 1:, :]
    out[:, :, 1:] += a[:, :, :-1]
    out[:, :, :-1] += a[:, :, 1:]
    return out / h**2

def solve(positions, weights, sigma=0.4, maxit=260, omega=0.25):
    rho = source_density(positions, weights, sigma)
    psi = np.zeros((N, N, N))
    for it in range(1, maxit + 1):
        phi = -Z + psi
        R = 4.0 * np.pi * rho - (div_flux(phi) - lap7(psi))
        psi_new = poisson_dirichlet(R)
        psi = (1.0 - omega) * psi + omega * psi_new
        if it % 50 == 0:
            res = np.max(np.abs(div_flux(-Z + psi) - 4.0 * np.pi * rho))
            if res < 1e-10:
                break
    res = np.max(np.abs(div_flux(-Z + psi) - 4.0 * np.pi * rho))
    # full potential and physical field g=-grad phi
    pf = np.empty((M, M, M))
    pf[1:-1, 1:-1, 1:-1] = -Z + psi
    pf[bnd_mask] = boundary_phi
    gx = -np.gradient(pf, h, axis=0, edge_order=1)
    gy = -np.gradient(pf, h, axis=1, edge_order=1)
    gz = -np.gradient(pf, h, axis=2, edge_order=1)
    return pf, gx, gy, gz, res

def field_at(gx, gy, gz, point):
    interp = [
        RegularGridInterpolator((xf, xf, xf), arr, bounds_error=False, fill_value=None)
        for arr in (gx, gy, gz)
    ]
    p = np.array(point, dtype=float).reshape(1, 3)
    return np.array([f(p)[0] for f in interp])

def main():
    print("=" * 92)
    print("wb_3d_solver_2026-12-18.py — 三维 p=3 双体求解原型 / 符号自检")
    print("=" * 92)
    print(f"N={N}, h={h}, L={L}; lambda(M=2Msun)={lam_phys/kau:.2f} kau; "
          f"x_env=E/a0={E_env/a0:.4f}")

    # S3: pure external field
    phi_ext = -Z.copy()
    D0 = div_flux(phi_ext)
    ok3 = np.max(np.abs(D0)) < 1e-12
    print(f"[S3] 纯外场: max|div flux| = {np.max(np.abs(D0)):.2e} -> {'PASS' if ok3 else 'FAIL'}")

    # S1: single source at origin, evaluate perturbation at r=1.0 and 2.0
    pf, gx, gy, gz, res1 = solve([(0.0, 0.0, 0.0)], [1.0], sigma=0.4, maxit=260)
    print(f"[S1] 单源 residual = {res1:.2e}")
    ok1 = True
    for name, pt in [("+x", (1.0, 0.0, 0.0)), ("+z", (0.0, 0.0, 1.0)),
                     ("-z", (0.0, 0.0, -1.0))]:
        g = field_at(gx, gy, gz, pt)
        u = g - np.array([0.0, 0.0, 1.0])
        rv = np.array(pt)
        dot = np.dot(u, rv)
        ok1 &= dot < 0
        C = -np.dot(u, rv / np.linalg.norm(rv)) * np.linalg.norm(rv)**2
        print(f"  {name}: g={np.round(g,4)}, u·r={dot:+.4f}, C_num={C:.4f}")
    print(f"  -> {'PASS' if ok1 else 'FAIL'}")

    # S2: equal masses at +/-1.0 along z (s=2 lambda); relative geometric acceleration
    pf, gx, gy, gz, res2 = solve([(0.0, 0.0, -1.0), (0.0, 0.0, 1.0)],
                                 [0.5, 0.5], sigma=0.4, maxit=260)
    g1 = field_at(gx, gy, gz, (0.0, 0.0, -1.0))
    g2 = field_at(gx, gy, gz, (0.0, 0.0, 1.0))
    dg = g2 - g1
    rhat = np.array([0.0, 0.0, 1.0])
    dot = np.dot(dg, rhat)
    ok2 = dot < 0
    C_rel = -dot * (2.0**2)  # s_tilde = 2
    gamma = 1.0 + C_rel * (a0 / E_env)
    print(f"[S2] 双源 residual = {res2:.2e}; g(-1)={np.round(g1,4)}, g(+1)={np.round(g2,4)}")
    print(f"  Δg·rhat = {dot:+.4e}; C_rel(s=2lambda) = {C_rel:.4f}; gamma = {gamma:.4f}")
    print(f"  -> {'PASS' if ok2 else 'FAIL'}")

    # 取向对照：等质量双源沿 x（垂直于外场 E=z）
    pf, gx, gy, gz, res2x = solve([(-1.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
                                  [0.5, 0.5], sigma=0.4, maxit=260)
    g1x = field_at(gx, gy, gz, (-1.0, 0.0, 0.0))
    g2x = field_at(gx, gy, gz, (1.0, 0.0, 0.0))
    dgx = g2x - g1x
    dotx = np.dot(dgx, np.array([1.0, 0.0, 0.0]))
    C_rel_x = -dotx * (2.0**2)
    gamma_x = 1.0 + C_rel_x * (a0 / E_env)
    print(f"[取向对照] 双源沿 x (垂直 E): residual={res2x:.2e}, "
          f"Δg·xhat={dotx:+.4e}, C_rel={C_rel_x:.4f}, gamma={gamma_x:.4f}")

    print("=" * 92)
    print("S1/S2/S3 符号约定：单源指向源、双源相对加速度沿 -r、纯外场回到 +e_z。")
    print("本脚本只验证符号与求解器原型；完整取向扫描与网格收敛留待下一步。")
    print("=" * 92)

if __name__ == "__main__":
    main()