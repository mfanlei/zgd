#!/bin/bash
# run_box_checks_2026-12-19.sh — 在本地 Terminal 运行：箱长复核（L=6, s=1/1.5；L=8, s=2 端点）
set -e
cd /Users/ryan/Documents/Paper/temp
PY=/Users/ryan/miniconda3/bin/python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

echo "[1/4] L=6 N=241 sigma=0.10 s=1.0,1.5 并行..."
$PY wb_stage2_s005_job.py 241 6.0 0.10 1.0 0.25 Z241L6_s010_s1  > wb_stage2_boxL6_s010_s1.log  2>&1 &
pid1=$!
$PY wb_stage2_s005_job.py 241 6.0 0.10 1.5 0.25 Z241L6_s010_s15 > wb_stage2_boxL6_s010_s15.log 2>&1 &
pid2=$!
wait $pid1 $pid2
cat wb_stage2_boxL6_s010_s1.log wb_stage2_boxL6_s010_s15.log

echo "[2/4] L=8 N=321 sigma=0.10 s=2.0 theta=0 ..."
$PY wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0 0  0.25 N321L8_s2_th0  > wb_theta_L8_N321_s010_s2_th0.log  2>&1
cat wb_theta_L8_N321_s010_s2_th0.log
echo "[3/4] L=8 N=321 sigma=0.10 s=2.0 theta=90 ..."
$PY wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0 90 0.25 N321L8_s2_th90 > wb_theta_L8_N321_s010_s2_th90.log 2>&1
cat wb_theta_L8_N321_s010_s2_th90.log
echo "[4/4] DONE"