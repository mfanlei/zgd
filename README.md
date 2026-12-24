# ZGD 论文配套代码（Z-几何动力学）

本仓库是 ZGD（Z-几何动力学）论文体系的配套计算代码，按物理主题和计算流程分区整理。当前收录论文一（ZGD01）与附篇01（ZGD附篇01）的全部数值代码及必要输入数据；论文二、论文三及附篇02–04以解析推导和代数计算为主，没有独立数值脚本。主结果统一采用**共享时间—视界通道的物理基准**

\[
Z_0=\frac{64.84}{70.85}=0.9151729,\qquad
a_{0,\rm bg}=Z_0a_0=1.8693554\times10^{-10}\ \mathrm{m\,s^{-2}},
\]

其中裸几何值 \(a_0=c^2/R_p=2.042625406\times10^{-10}\,\mathrm{m\,s^{-2}}\)（\(R_p=4.4\times10^{26}\,\mathrm{m}\)）。公开仓库只保留物理基准主结果，不混用裸基准。

## 1. 目录结构

```text
代码/
├── README.md
├── requirements.txt
├── .gitignore
├── 01_closure_forward/           闭合、2/π 几何起源、三维正演与 NGC 6503
├── 02_sparc_stats/               SPARC 物理基准统计、RAR、q/Σ_c/C、P7 联合拟合
├── 03_wide_binary/               宽双星两点源 p=3 三维直解与预言
├── 04_bullet_cluster/            子弹星系团 1E 0657-56 偏移与牛顿对照
├── 05_lensing/                   星系团强透镜（BCG+ICM 模型与 f_bar 扫描）
├── 06_cosmology/                 DESI BAO、CMB 阶段C、Madau 附录与 Δ(z) 重整化脚本
├── 07_solar_system_local_env/    太阳系约束与银河系局域环境场
└── 08_appendix01_cmb_h0/         附篇01：局部 H0–物质密度相关性（Cosmicflows-4）
```

## 2. 环境与运行方式

```bash
pip install -r requirements.txt
python 02_sparc_stats/sparc09.py
```

- Python 3.9 及以上；依赖 `numpy`、`scipy`、`matplotlib`、`pandas`，附篇01 另需 `healpy`（已列入 `requirements.txt`）。CMB 阶段C另需 `camb==2.0.5`、`emcee==3.1.6`、`clipy-like==0.15` 与 NumPy 2.x，见 `06_cosmology/cmb_stageC/requirements-cmb.txt`。
- 核心脚本统一使用**相对于脚本自身目录**的路径读取数据与写出结果，因此可以从仓库根目录或任意工作目录直接运行；每个目录所需的数据文件已随对应目录附上。
- 公开仓库只包含编号 `01`–`08` 的目录、`README.md`、`requirements.txt` 与 `.gitignore`；历史旧版与辅助脚本不在公开仓库中。
- 运行宽双星扫描前请确认机器负载；`03_wide_binary/` 中的 `.sh` 为批量/续跑脚本，`wb_theta_*.log` 等日志既是生产记录，也是 `wb_phase_avg_final_2026-12-19.py` 与 `wb_phase_low.py` 的输入数据，请勿删除。
- 本仓库只收录代码与必要输入数据，不保证每个脚本自动生成与论文排版完全一致的图；生成的图片、日志会写回脚本目录。

## 3. 各目录内容

### 01_closure_forward

闭合关系、2/π 几何因子、三维 \(p=3\) 求解器、正向几何与 NGC 6503 端到端检验。

- `kappa_solver2.py`：共享轴对称有限体积 \(p=3\) 求解器。
- `ring_projection_derive.py`、`geom_slope_rules.py`、`geom_q_bound.py`、`n_float_scan.py`：\(2/\pi\) 投影因子、闭合斜率规则与 \(q\) 边界。
- `spherical_branch_derive.py`、`k_achievable_range.py`、`direction_flux.py`：球对称分支、椭球扫描与方向通量。
- `disk_family_scan.py`、`disk_gas_scan.py`、`channel_decomp_v2.py`：盘模型与 NGC 6503 数据加载。
- `forward_geo_twopi.py`、`forward_ngc6503_twopi.py`、`b2_a0app_twopi.py`：正向几何、NGC 6503 端到端检验与 175 星系表观标度统计。
- `thickness_effect_check.py`、`thickness_sb_fit_2026-12-19.py`：盘厚度修正。
- `physical_sparc_tables_2026-12-19.py`：物理基准九箱表、\(n\) 浮动与六规则族。
- `w0_n_sensitivity.py`：闭合参数敏感度。

数据：`MassModels_Lelli2016c.mrt.txt`、`SPARC_Table1_Lelli2016.mrt`。

### 02_sparc_stats

物理基准下的 SPARC 175 星系统计。

- `sparc09.py`：渐近速度偏移、速度比值图与 \(\Delta\) 高估断层（`sparc_zgd_validation.png`、`sparc_delta_overestimation.png`）。
- `sparc17.py`：175 星系外围最多 5 点统计（4 个仅 4 点星系取全部 4 点）：\(\eta\)、\(g\) 分布、\(q\) 分组、\(g>1\) 与属性检验。对应旧名 `full175_stats_physical.py`。
- `c_q_verification.py`：\(q\)、\(g\)、\(C_{\rm ours}\) 分解与图。
- `rar_truncation_test.py`：RAR 单参数拟合（\(g_{\rm RAR}=0.6901\)）与 \(f_{\rm trunc}\) 反演；输出 `direction2_rar_fit.png`、`direction2_ftrunc.png`。
- `sigma_c_coverage.py`：\(\Sigma_c\) 与星系覆盖度检验。
- `p7_joint_fit_physical_2026-12-19.py`：物理基准十五箱联合拟合（自包含，不依赖旧裸基准脚本）。

数据：`MassModels_Lelli2016c.mrt.txt`、`SPARC_Table1_Lelli2016.mrt`。

### 03_wide_binary

宽双星原始 \(p=3\) 方程两点源三维直解及环境修正预言。

- `wb_3d_solver_2026-12-18.py`、`wb_3d_scan_2026-12-18.py`、`wb_3d_box_2026-12-18.py`、`wb_3d_small_2026-12-18.py`：三维求解与收敛/箱长检查。
- `wb_theta_job_2026-12-19.py`、`wb_stage2_s005_job.py`：角度与参数任务。
- `wb_phase_avg_final_2026-12-19.py`：相位平均主表；`wb_phase_low.py`：低 \(s/\lambda\) 两点补算。
- `wide_env_model_2026-12-18.py`、`wb_env_predictions.py`：局域环境模型与最终预言插值（对应主稿 `wb_env_predictions.py`）。
- `run_box_checks_2026-12-19.sh`、`wb_auto_chain_2026-12-19.sh`：批量运行脚本。


### 04_bullet_cluster

- `bullet01a.py`：ZGD 有效引力场（物理基准 \(a_{0,\rm bg}\)）与透镜峰偏移计算；输出 `zgd_bullet_cluster_baseline.png`。
- `bullet_newton_only01.py`：纯牛顿对照。

### 05_lensing

- `lensing_model.py`：共享模型与延展牛顿偏折的视线积分（`bcgicm.py` 与 `bcgicm_fbar_scan.py` 的必需依赖，须同目录）。
- `bcgicm.py`：基准模型与质量比扫描。
- `bcgicm_fbar_scan.py`：不同重子分数 \(f_{\rm bar}\) 的二维扫描。
- `verify_corrected.py`：独立 Gauss–Legendre 复核（已统一使用物理基准 \(A_0=Z_0c^2/R_p\)）。
- `lensing_appB_check.py`：附录 B 检查脚本（同样使用物理基准）。

### 06_cosmology

- `step1.py`–`step4.py`：DESI BAO 逐级拟合与重整化检验。
- `caijue.py`：附录数值复现。
- `madau_fit.py`：Madau 附录拟合；输出 `zgd_madau_fit_v2.png`。
- `z0_error_check_2026-12-20.py`：用 DESI DR2 协方差与双幂律模型重算 \(H_0\) 的局部 Hessian 统计误差，\(64.84\pm0.85\)，并传播到 \(Z_0=0.9152\pm0.0120\)；日志同名 `.log`。
- `dz_renorm_test.py`、`dz_renorm_test_time.py`：\(\delta(z)\) 重整化测试。
- `cmb_stageC/`：Appendix P 的官方 Planck 似然全谱检验链与 Appendix O 的最后散射壳层厚度复算链；入口见 `cmb_stageC/README.md`。
- 数据：`desi_gaussian_bao_ALL_GCcomb_mean.txt`、`desi_gaussian_bao_ALL_GCcomb_cov.txt`。CMB 阶段C的 Planck 官方 likelihood 数据不随仓库分发，需按 `cmb_stageC/README.md` 单独下载。

### 07_solar_system_local_env

- `mw_local_env.py`：太阳邻域银河系局域重子场/环境场模型（物理基准）。
- `solar_system_constraint_2026-12-19.py`：土星处太阳系约束与 \(f_{\rm trunc}\) 尾指数要求。

### 08_appendix01_cmb_h0

- `habo01.py`：附篇01 全部数据处理、相关性检验与出图脚本；输入为同目录 `table3.dat`，生成 HEALPix 图与散点图。
- `table3.dat`：Cosmicflows-4 星系群表（37,825 个有效星系群）。

### 公开范围说明

公开仓库只保留上述编号 `01`–`08` 的目录以及 `README.md`、`requirements.txt`、`.gitignore`。所有运行所需的输入数据均放在对应目录内；辅助核对脚本与历史裸基准旧版仅作本地留存，不随仓库发布。

## 4. 主稿脚本名与本仓库对应

| 主稿中提到的文件名 | 本仓库位置 |
|---|---|
| `sparc09.py` | `02_sparc_stats/sparc09.py`（物理基准） |
| `sparc17.py` | `02_sparc_stats/sparc17.py`（物理基准 175 星系统计） |
| `c_q_verification.py` | `02_sparc_stats/c_q_verification.py` |
| `rar_truncation_test.py` | `02_sparc_stats/rar_truncation_test.py` |
| `sigma_c_coverage.py` | `02_sparc_stats/sigma_c_coverage.py` |
| `p7_joint_fit_physical_2026-12-19.py` | `02_sparc_stats/p7_joint_fit_physical_2026-12-19.py` |
| `bullet01a.py`、`bullet_newton_only01.py` | `04_bullet_cluster/` |
| `bcgicm.py`、`bcgicm_fbar_scan.py` | `05_lensing/` |
| `madau_fit.py`、`step1.py`–`step4.py`、`caijue.py` | `06_cosmology/` |
| `z0_error_check_2026-12-20.py` | `06_cosmology/z0_error_check_2026-12-20.py` |
| `reproduce_appendixO.py` | `06_cosmology/cmb_stageC/reproduce_appendixO.py`（附录 O） |
| `stageC3_formal_mcmc.py` | `06_cosmology/cmb_stageC/stageC3_formal_mcmc.py`（共享背景/CAMB 库） |
| `stageC4_official_plik.py`、`stageC4_official_map.py`、`stageC4_official_mcmc.py`、`stageC4_final_comparison.py` | `06_cosmology/cmb_stageC/`（附录 P 官方似然链） |
| `stageC5_fixedDR2_forward.py`、`stageC5_lensing_point.py` | `06_cosmology/cmb_stageC/`（附录 P 前向与 lensing 检查） |
| `stageC14_visibility_weighting.py`、`stageC18_synchronous_compression_projection.py` | `06_cosmology/cmb_stageC/`（附录 O 辅助核对） |
| `mw_local_env.py` | `07_solar_system_local_env/mw_local_env.py` |
| `wb_3d_solver_*`、`wb_3d_scan_*`、`wb_theta_job_*` | `03_wide_binary/` |
| `wb_phase_avg_final_*`、`wb_phase_low.py` | `03_wide_binary/` |
| `wb_env_predictions.py` | `03_wide_binary/wb_env_predictions.py` |
| `habo01.py`（附篇01） | `08_appendix01_cmb_h0/habo01.py` |

其余论文脚本名与 `01_closure_forward/`、`05_lensing/` 中同名文件对应。

## 5. 复跑核对基准（物理基准）

快速运行核心脚本时应看到以下量级（四舍五入）：

- `sparc09.py`：\(V_{\rm pred}/V_{\rm obs}\) 中位 `1.100`（68% CI `1.087–1.113`），均值 `1.157`；点质量违反 `35/175`；盘主导与中心集中组 \(\Delta\) 差 `0.0563/0.0037`，\(p=3.18\times10^{-13}\)。
- `sparc17.py`：\(\eta\) 中位 `0.5516`、违反 `15/175`；\(g\) 中位 `0.5941`、IQR `[0.4429,0.7452]`；\(q\) 中位 `0.1947`；\(q\ge0.1\) 中位 \(g=0.5900\)（\(N=170\)），\(q<0.1\) 中位 \(g=0.6939\)（\(N=5\)），差 `0.1039`、\(p=0.2661\)；\(g>1\) 为 `22/175=12.57%`。
- `rar_truncation_test.py`：线性拟合 \(g_{\rm RAR}=0.6901\)；未截断 \(x>3\) 中位 `−0.088 dex`、\(z=-2.6\)；加截断后 `+0.007 dex`、\(z=+0.1\)。
- `sigma_c_coverage.py`：\(\Sigma_c\approx426.8\,M_\odot/{\rm pc^2}\)；自由斜率 `0.245±0.014`；强制斜率拟合 \(\Sigma_{c,\rm fit}=304.4\,M_\odot/{\rm pc^2}\)。
- `bullet01a.py`：\(g_{\rm eff}\) 范围 `[1.534e-11, 1.814e-9] m/s²`；主团平均 \(g_{\rm eff,1}/g_{N,1}=4.50\)；\(\rho_{\rm eff}\) 峰值 `3.136e-21 kg/m³`；峰位 `(0.4774, 0.0038) Mpc`、预言偏移 `0.4775 Mpc = 99.5″`，偏移比值 `0.796`；次团核心 \(g_{\rm geo}/g_N=0.4217\)。
- `c_q_verification.py`：\(C_{\rm ours}\) 中位约 `0.830`；全样本 \(q,g\) 中位约 `0.195/0.594`。
- `06_cosmology/cmb_stageC/reproduce_appendixO.py`：\(\omega_c^{\rm bare}=0.123434\)、\(\omega_c^{\rm floor}=0.120831\)、\(\omega_c^{\rm est}=0.120172\)、\(\omega_b=0.022274\)；可见度分位 \(Q_{16}/Q_{50}/Q_{84}\approx956.2/1061.0/1145.1\)；全宽 \(4.92\%/10.08\%/15.49\%\)。
- `06_cosmology/cmb_stageC/stageC4_final_comparison.py`（用归档链）：\(\Delta\log L_{\rm max}\simeq3.81\)、\(\Delta{\rm AIC}\simeq-3.62\)、\(H_{0,\rm DPL}-H_{0,\Lambda CDM}\simeq-3.89\)；完整结果写入 `results/stageC4_mcmc_comparison.json`。
- `08_appendix01_cmb_h0/habo01.py`：有效星系群 `37825`、有效像素 `2489`；\(H_0\) 中位 `67.608 km/s/Mpc`、标准差 `5.239`；Spearman \(r=-0.1287\)（\(p=1.16\times10^{-10}\)）、Pearson \(r=-0.1408\)（\(p=1.72\times10^{-12}\)）。

## 6. 数据与来源

以下数据除特别注明外均随仓库提供，便于直接复跑；若需从原始来源重新下载或文件过大无法随仓库分发，使用下表入口。表中链接按原工作区保存的下载记录整理。

| 数据 | 仓库内文件 | 原始来源 / 下载入口 | 引用与说明 |
|---|---|---|---|
| SPARC 旋转曲线与表 1 | `01_closure_forward/MassModels_Lelli2016c.mrt.txt`、`01_closure_forward/SPARC_Table1_Lelli2016.mrt`；`02_sparc_stats/` 下同文件副本 | <https://astroweb.cwru.edu/SPARC/> | Lelli, McGaugh & Schombert (2016), AJ 152, 157；`01` 与 `02` 各存一份，保证各目录脚本可独立按相对路径运行 |
| DESI BAO 均值与协方差 | `06_cosmology/desi_gaussian_bao_ALL_GCcomb_mean.txt`、`06_cosmology/desi_gaussian_bao_ALL_GCcomb_cov.txt` | <https://data.desi.lbl.gov/public/papers/y3/bao-cosmo-params/README.html>；<https://github.com/CobayaSampler/bao_data/tree/master/desi_bao_dr2> | DESI BAO Gaussian `ALL_GCcomb` 均值与协方差；两个入口均来自原下载记录 |
| Cosmicflows-4 星系群表 | `08_appendix01_cmb_h0/table3.dat` | <https://cdsarc.cds.unistra.fr/viz-bin/cat/J/ApJ/944/94> | CDS/VizieR 目录 `J/ApJ/944/94`；若 CDS 路径调整，可按该目录号检索；`table3.dat` 为附篇01 输入（约 4.9 MB，已随仓库提供） |
| Planck 2018 官方 likelihood（`plc_3.0`） | 不随仓库分发（外部大文件） | Planck Legacy Archive <https://pla.esac.esa.int/>；数据包名 `COM_Likelihood_Data-baseline_R3.00.tar.gz` | 解压后得到 `baseline/plc_3.0/`，设置 `ZGD_PLANCK_LIKELIHOOD_DIR` 指向它；所需子路径见 `06_cosmology/cmb_stageC/README.md`。不下载该数据时，附录 O 的 `reproduce_appendixO.py` 仍可独立运行，附录 P 的官方似然链不可运行 |
| CMB MCMC 归档链 | `06_cosmology/cmb_stageC/results/stageC4_dpl_chain.npz`、`stageC4_lcdm_chain.npz` | 本仓库 `06_cosmology/cmb_stageC/results/` 归档输出 | 约 0.8–0.9 MB/个；用于 `stageC4_final_comparison.py` 免重跑 MCMC；若不上传，可按下节命令重跑约 3 小时/模型 |
| 宽双星生产日志 | `03_wide_binary/wb_theta_*.log`、`03_wide_binary/wb_stage2_*.log` | 本仓库 `03_wide_binary/` 的生产输出 | 不是外部下载数据；既是生产记录，也是 `wb_phase_avg_final_2026-12-19.py` 与 `wb_phase_low.py` 的输入，请勿删除 |

## 7. 维护说明与诚实清单

- 本仓库整理自 ZGD 论文工作区中的现行/归档代码；`01`–`08` 核心目录全部 `.py` 已通过语法编译，主要脚本已在仓库之外的干净副本中直接运行核对。
- 为保证可移植性，复制到本仓库时统一做了**相对脚本目录的路径处理**（输入数据与输出定位到脚本所在目录），并统一了全部数值脚本的物理基准 \(A_0=Z_0c^2/R_p\) 与现行主闭合参数；没有改变主结果口径。`03_wide_binary/` 下的两个 `.sh` 批处理脚本也已改为 `cd "$(dirname "$0")"` 与 `${PYTHON:-python3}`，不再依赖本机绝对路径。
- 裸基准与迁移期的历史脚本已移入工作区本地参考 `归档/代码_本地参考/99_legacy/bare_to_physical_transition_2026-12-19/`，不随公开仓库发布；`forward_ngc6503_twopi.py` 中可选的 `thick_block_field_probe` 辅助核对未随仓库发布，缺失时自动跳过并在输出中注明。
- 公开仓库之外的本地辅助与历史脚本未逐项重跑，不作为论文数值依据。
- 本仓库不包含论文 PDF、编译产物与全部图件；图片由对应脚本运行生成。
