#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cluster-core strong lensing: f_bar scan (corrected version).
Saves lensing_fbar_scan.png in OUT_DIR (default: .).
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lensing_model import fill_ratio

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else HERE
ratios = np.logspace(np.log10(0.02), np.log10(10.0), 70)
fbars = [0.20, 0.10, 0.05]
labels = [r"Group core ($f_{\rm bar}=0.20$)", r"Rich cluster ($f_{\rm bar}=0.10$)", r"ICM-dominated ($f_{\rm bar}=0.05$)"]
colors = ["tab:blue", "tab:orange", "tab:red"]

print("f_bar scan (corrected)")
print(f"{'ratio':>7} | " + " | ".join(f"fbar={fb:.2f}" for fb in fbars))
for r in [0.03, 0.05, 0.10, 1.00, 1.39, 1.93, 3.00]:
    print(f"{r:7.2f} | " + " | ".join(f"{fill_ratio(r, fb):9.3f}" for fb in fbars))

fig, ax = plt.subplots(figsize=(9, 6))
for fb, color, label in zip(fbars, colors, labels):
    vals = np.array([fill_ratio(r, fb) for r in ratios])
    ax.plot(ratios, vals, "-", color=color, lw=2, label=label)
ax.axhline(1.0, color="k", ls="--", lw=1.5, label="Perfect fill (ratio = 1)")
ax.axhspan(0.9, 1.1, color="green", alpha=0.15, label="±10% band")
ax.axvline(0.03, color="gray", ls=":", lw=2, label=r"Typical rich cluster ($M_{\rm BCG}/M_{\rm ICM}\sim0.03$)")
ax.set_xscale("log")
ax.set_xlabel(r"$M_{\rm BCG}/M_{\rm ICM}$")
ax.set_ylabel(r"Geometric term / gap ($\alpha_{\rm geo}/\Delta\alpha$)")
ax.set_title("Cluster Core Lensing: Gap Filling vs. Baryon Fraction")
ax.set_ylim(0, 6.0)
ax.legend(fontsize=9, loc="upper right")
ax.grid(alpha=0.3, which="both")
plt.tight_layout()
out = os.path.join(OUT_DIR, "lensing_fbar_scan.png")
plt.savefig(out, dpi=200)
plt.close()
print("saved:", out)
