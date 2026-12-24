# CMB stage-C code for the CMB full-spectrum consistency appendix

This directory contains the numerical chain behind the zgd-01 CMB
full-spectrum consistency appendix (`app:cmb_check`, the final appendix).
It is deliberately self-contained; the official Planck 2018 likelihood data
are external and are not redistributed here.

## Files

| File | Purpose |
|---|---|
| `stageC3_formal_mcmc.py` | Shared DPL/LCDM background, CAMB spectra and DESI BAO model. Its `main()` is the older binned-diagonal C3 chain, not the final CMB appendix result; the other scripts import it as a model library. |
| `stageC4_official_plik.py` | Single-point official Planck Plik-lite + low-\(\ell\) smoke test. |
| `stageC4_official_map.py` | MAP comparison with the official Planck likelihoods. |
| `stageC4_official_mcmc.py` | Official-likelihood MCMC (24 walkers, 1300 steps, burn 300 in the paper). |
| `stageC4_final_comparison.py` | Posterior table, derived quantities and DPL/LCDM comparison. |
| `stageC5_fixedDR2_forward.py` | Fixed-DESI-DR2 background forward check. |
| `stageC5_lensing_point.py` | Fixed-point CMB-marged lensing check. |
| `cmb_paths.py` | Shared paths. |
| `data/planck_binned/` | Small Planck 2018 binned TT/TE/EE spectra required by the C3 model import. |
| `data/starts/` | Small MAP/starting JSON files. |
| `results/` | Archived chains and reference outputs used by the comparison scripts. |

## Environment

```bash
pip install -r requirements-cmb.txt
```

The code needs `camb==2.0.5`, `emcee==3.1.6`, `clipy-like==0.15` and
NumPy 2.x (`np.trapezoid`).

## External Planck likelihood data

Download the Planck 2018 baseline likelihood data (`plc_3.0`) from the
Planck Legacy Archive (<https://pla.esac.esa.int/>; package
`COM_Likelihood_Data-baseline_R3.00.tar.gz`) and point the code at the
extracted `baseline/plc_3.0/` directory:

```bash
export ZGD_PLANCK_LIKELIHOOD_DIR=/path/to/plc_3.0
```

The expected subpaths are

```text
$ZGD_PLANCK_LIKELIHOOD_DIR/hi_l/plik_lite/plik_lite_v22_TTTEEE.clik
$ZGD_PLANCK_LIKELIHOOD_DIR/low_l/commander/commander_dx12_v3_2_29.clik
$ZGD_PLANCK_LIKELIHOOD_DIR/low_l/simall/simall_100x143_offlike5_EE_Aplanck_B.clik
$ZGD_PLANCK_LIKELIHOOD_DIR/lensing/smicadx12_Dec5_ftl_mv2_ndclpp_p_teb_consext8_CMBmarged.clik_lensing
```

## Reproduction commands

```bash
python stageC4_official_plik.py
python stageC4_official_map.py --model dpl
python stageC4_official_map.py --model lcdm
python stageC4_official_mcmc.py --model dpl --nwalkers 24 --nsteps 1300 --burn 300
python stageC4_official_mcmc.py --model lcdm --nwalkers 24 --nsteps 1300 --burn 300
python stageC4_final_comparison.py
python stageC5_fixedDR2_forward.py
python stageC5_lensing_point.py
```

The archived chains in `results/` let `stageC4_final_comparison.py` run
without repeating the two 1300-step MCMC runs.  Re-running
`stageC4_official_mcmc.py` overwrites the corresponding chain and summary.

## Model convention note

The entire C3/C4/C5 production chain uses the Planck 2018 baseline neutrino
convention: one massive neutrino species with `mnu=0.06` eV,
`num_massive_neutrinos=1`, `nnu=3.046`.  Results archived in `results/` were
produced with this convention; the older massless-neutrino (`mnu=0`) outputs
are kept only as a historical comparison outside the public code tree.
