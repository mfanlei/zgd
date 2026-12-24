#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Portable paths for the CMB stage-C code.

The official Planck 2018 likelihood data are not redistributed with this
repository.  Point ``ZGD_PLANCK_LIKELIHOOD_DIR`` at the directory containing
``plc_3.0`` (normally ``.../baseline/plc_3.0``).
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"
PLANCK_BINNED_DIR = DATA_DIR / "planck_binned"
STARTS_DIR = DATA_DIR / "starts"
RESULTS_DIR = PACKAGE_DIR / "results"
DESI_DIR = PACKAGE_DIR.parent  # 06_cosmology

_env = os.environ.get("ZGD_PLANCK_LIKELIHOOD_DIR")
if _env:
    PLANCK_LIKELIHOOD_DIR = Path(_env).expanduser().resolve()
else:
    PLANCK_LIKELIHOOD_DIR = DATA_DIR / "planck_likelihood" / "baseline" / "plc_3.0"

PLIK_LITE = PLANCK_LIKELIHOOD_DIR / "hi_l" / "plik_lite" / "plik_lite_v22_TTTEEE.clik"
COMMANDER = PLANCK_LIKELIHOOD_DIR / "low_l" / "commander" / "commander_dx12_v3_2_29.clik"
SIMALL = PLANCK_LIKELIHOOD_DIR / "low_l" / "simall" / "simall_100x143_offlike5_EE_Aplanck_B.clik"
LENS_PATH = (
    PLANCK_LIKELIHOOD_DIR
    / "lensing"
    / "smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8_CMBmarged.clik_lensing"
)

DESI_MEAN = DESI_DIR / "desi_gaussian_bao_ALL_GCcomb_mean.txt"
DESI_COV = DESI_DIR / "desi_gaussian_bao_ALL_GCcomb_cov.txt"


def ensure_results_dir() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def first_existing(*paths: Path) -> Path:
    """Return the first existing path, else the first path (for a clear error)."""
    for p in paths:
        if p.exists():
            return p
    return paths[0]