#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cluster-core strong lensing: baseline scan for f_bar=0.20 (corrected version).
Saves lensing_mass_ratio_scan.png in OUT_DIR (default: .).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from lensing_model import fill_ratio, residual_percent_of_obs

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else HERE

ratios = np.logspace(np.log10(0.1), np.log10(10.0), 60)
fill = np.array([fill_ratio(r, 0.20) for r in ratios])
resid = 100.0 * (1.0 - 0.20) * (1.0 - fill)

print("f_bar=0.20 baseline scan (corrected)")
print(f"{'ric':>8} {'fill':>8} {'resid_obs[%]':>12}")
for r in [0.03, 0.05, 0.10, 1.00, 1.39, 1.93, 3.00]:
    f = fill_ratio(r, 0.20)
    print(f"{r:8.3f} {f:8.3f} {residual_percent_of_obs(r,0.20):12.2f}")

for lvl in [1.05, 1.00, 0.95]:
    roots = []
    for i in range(len(ratios) - 1):
        if (fill[i] - lvl) * (fill[i + 1] - lvl) < 0:
            roots.append(brentq(lambda rr: fill_ratio(rr, 0.20) - lvl, ratios[i], ratios[i + 1]))
    print(f" fill={lvl:.2f} crossing: " + ", ".join(f"{x:.4f}" for x in roots))

fig, ax1 = plt.subplots(figsize=(8, 5))
ax1.plot(ratios, fill, "o-", color="tab:blue", lw=2, ms=3, label="Geometric term / gap")
ax1.axhline(1.0, color="k", ls="--", lw=1.5, label="Perfect fill")
ax1.axhspan(0.95, 1.05, color="green", alpha=0.12, label="±5% band")
# 5% window (computed above)
r_hi = brentq(lambda rr: fill_ratio(rr, 0.20) - 1.05, ratios[0], 2.0)
r_lo = brentq(lambda rr: fill_ratio(rr, 0.20) - 0.95, 1.0, ratios[-1])
r_one = brentq(lambda rr: fill_ratio(rr, 0.20) - 1.0, 0.5, 3.0)
for x in [r_lo, r_hi]:
    ax1.axvline(x, color="tab:orange", ls=":", lw=1.3)
ax1.axvline(r_one, color="tab:green", ls="-", lw=1.0, alpha=0.6)
ax1.set_xscale("log")
ax1.set_xlabel("$M_{\\mathrm{BCG}} / M_{\\mathrm{ICM}}$")
ax1.set_ylabel("$\\alpha_{\\mathrm{geo}} / (\\alpha_{\\mathrm{obs}} - \\alpha_N)$", color="tab:blue")
ax1.tick_params(axis="y", labelcolor="tab:blue")
ax1.set_ylim(0.85, 1.9)
ax2 = ax1.twinx()
ax2.plot(ratios, resid, "s--", color="tab:red", alpha=0.6, ms=3, label="Residual gap / $\\alpha_{obs}$ (%)")
ax2.set_ylabel("Residual gap / $\\alpha_{obs}$ (%)", color="tab:red")
ax2.tick_params(axis="y", labelcolor="tab:red")
ax2.set_ylim(-50, 50)
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)
ax1.set_title("Cluster Core Lensing: Gap Filling vs. Core Concentration")
ax1.grid(alpha=0.3, which="both")
plt.tight_layout()
out = os.path.join(OUT_DIR, "lensing_mass_ratio_scan.png")
plt.savefig(out, dpi=200)
plt.close()
print("saved:", out)
