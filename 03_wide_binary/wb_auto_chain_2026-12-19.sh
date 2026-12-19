#!/bin/bash
# wb_auto_chain_2026-12-19.sh
# 等待当前 run_box_checks 的 L8 N321 s=2 端点完成；随后自动：
#   (0) 若两个端点日志缺失则自行补跑
#   (1) L6 N241 sigma=0.10 s=1,1.5 全角度表
#   (2) 检查点：比较 L8 与 L6 的 s=2 gap；差 >0.02 则停止并写 NEEDS_REVIEW
#   (3) 通过则跑 L8 N321 s=2 中间角度 15..75
#   (4) 跑 L12 N161 sigma=0.30 s=3,4,5 全角度表
set -u
cd /Users/ryan/Documents/Paper/temp
PY=/Users/ryan/miniconda3/bin/python
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
MASTER=wb_auto_chain_master_2026-12-19.log
exec >> "$MASTER" 2>&1
echo "========== $(date '+%F %T') auto chain start =========="

run_one () {
  local log="$1"; shift
  echo "---------- $(date '+%F %T') RUN: $* -> $log"
  if "$PY" "$@" >> "$log" 2>&1; then
    tail -n 1 "$log"
  else
    echo "!!! FAILED: $*" | tee -a wb_auto_chain_failures_2026-12-19.log
    tail -n 3 "$log"
  fi
}

# Wait for current box-check script and any current L8 theta job
while pgrep -f "run_box_checks_2026-12-19.sh" >/dev/null 2>&1 || \
      pgrep -f "wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0" >/dev/null 2>&1; do
  echo "$(date '+%F %T') waiting for current L8 endpoints..."
  sleep 60
done

# If endpoint logs missing, run them sequentially
if [ ! -s wb_theta_L8_N321_s010_s2_th0.log ]; then
  run_one wb_theta_L8_N321_s010_s2_th0.log wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0 0 0.25 N321L8_s2_th0
fi
if [ ! -s wb_theta_L8_N321_s010_s2_th90.log ]; then
  run_one wb_theta_L8_N321_s010_s2_th90.log wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0 90 0.25 N321L8_s2_th90
fi

# (1) L6 full theta table s=1,1.5
L6LOG=wb_theta_L6_N241_s010_2026-12-19.log
for s in 1.0 1.5; do
  for th in 0 15 30 45 60 75 90; do
    run_one "$L6LOG" wb_theta_job_2026-12-19.py 241 6.0 0.10 "$s" "$th" 0.25 "N241L6_s${s}_th${th}"
  done
done

# (2) checkpoint L8 vs L6 at s=2
CHECK=$("$PY" - <<'PY'
import re
def read(path):
    try: return open(path).read()
    except: return ''
def C(path):
    t=read(path); m=re.search(r'C=([0-9.]+)',t)
    return float(m.group(1)) if m else None
def pair(path):
    t=read(path); m=re.search(r'par=([0-9.]+)\s+perp=([0-9.]+)',t)
    return (float(m.group(1)),float(m.group(2))) if m else (None,None)
c0=C('wb_theta_L8_N321_s010_s2_th0.log'); c90=C('wb_theta_L8_N321_s010_s2_th90.log')
p0,p90=pair('wb_stage2_boxL6_s010_s2.log')
if None in (c0,c90,p0,p90):
    print('MISSING')
else:
    g8=c0-c90; g6=p0-p90; diff=abs(g8-g6)
    print(f'OK gapL8={g8:.5f} gapL6={g6:.5f} diff={diff:.5f}')
    print('PASS' if diff<=0.02 else 'FAIL')
PY
)
echo "$(date '+%F %T') checkpoint: $CHECK"
if ! echo "$CHECK" | grep -q "^PASS"; then
  echo "$CHECK" > wb_auto_chain_NEEDS_REVIEW_2026-12-19.txt
  echo "========== $(date '+%F %T') STOPPED AT CHECKPOINT =========="
  date > wb_auto_chain_STOPPED_2026-12-19.txt
  exit 0
fi

# (3) L8 intermediate angles s=2
L8LOG=wb_theta_L8_N321_s010_s2_extra_2026-12-19.log
for th in 15 30 45 60 75; do
  run_one "$L8LOG" wb_theta_job_2026-12-19.py 321 8.0 0.10 2.0 "$th" 0.25 "N321L8_s2_th${th}"
done

# (4) L12 full theta table s=3,4,5
L12LOG=wb_theta_L12_N161_s030_2026-12-19.log
for s in 3.0 4.0 5.0; do
  for th in 0 15 30 45 60 75 90; do
    run_one "$L12LOG" wb_theta_job_2026-12-19.py 161 12.0 0.30 "$s" "$th" 0.25 "N161L12_s${s}_th${th}"
  done
done

echo "========== $(date '+%F %T') AUTO CHAIN DONE =========="
date > wb_auto_chain_DONE_2026-12-19.txt
