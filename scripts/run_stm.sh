#!/bin/bash
# States that matter, CPU side (pnp_protocol state_filter_v2 states_that_matter; side comparison, not RSS). Waits for the WM-imagination
# eval chain (PID arg 1). Everything here runs on the CPU (RSS_DEVICE=cpu) because the no-play critic trains on the GPU meanwhile.
# 1 topple direction in the policy's real failures, 2 copy data, 3 critic start cache, 4 world model, 5 gate, 6 Fig. A, 7 60-episode trial.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; L=results/program_b/wm_stm/chain.log; mkdir -p results/program_b/wm_stm
while kill -0 "$1" 2>/dev/null; do sleep 60; done
say() { echo "$* $(date)" >> $L; }
source scripts/best_filter_env.sh; export PNP_NOBJ=8 MUJOCO_GL=egl RSS_DEVICE=cpu PYTHONUNBUFFERED=1
say "start"
for st in fresh clut; do
  lay=""; [ $st = clut ] && lay="PNP_LAYOUTS=t0,t1,t2,t3,t4"
  [ -f results/pnp/topple_dir/td_${st}_policy_summary.json ] || {
    env $lay TD_RUN=1 TD_TAG=td_${st}_policy PNP_ARM=policy $PY eval/topple_dir.py run td_${st}_policy 140000 200 16 >> results/program_b/wm_stm/topple_dir.log 2>&1
    $PY eval/topple_dir.py summary td_${st}_policy vary_${st}_policy >> results/program_b/wm_stm/topple_dir.log 2>&1; }
  say "topple direction $st done"
done
( export PNP_VARY=1 GP_STOP_AT_FAIL=1 PNP_LAYOUTS=@layouts_clutter:10
  $PY eval/wm_stm.py record 16 >> results/program_b/wm_stm/record.log 2>&1 && say "copies recorded" || { say "record FAILED"; exit 1; }
  $PY eval/wm_stm.py starts >> results/program_b/wm_stm/record.log 2>&1 && say "critic start cache written" || say "starts FAILED"
  OMP_NUM_THREADS=8 $PY eval/wm_stm.py train results/program_b/wm_stm/wm_stm.pt 20000 >> results/program_b/wm_stm/train.log 2>&1 && say "world model trained" || { say "train FAILED"; exit 1; }
  $PY eval/wm_stm.py gate results/program_b/wm_stm/wm_stm.pt >> results/program_b/wm_stm/train.log 2>&1; say "gate done" ) || exit 1
export JF_SUFFIX=_C10g PNP_ARM=chunk
WMI_MODEL=results/program_b/wm_stm/wm_stm.pt SEP_WM_TAG=_stm SEP_PROCS=8 $PY eval/sep_phase_wm.py run >> results/program_b/wm_stm/figA.log 2>&1 && \
  WMI_MODEL=results/program_b/wm_stm/wm_stm.pt SEP_WM_TAG=_stm $PY eval/sep_phase_wm.py plot >> results/program_b/wm_stm/figA.log 2>&1; say "Fig. A done"
WMI_RUN=1 WMI_MODEL=results/program_b/wm_stm/wm_stm.pt $PY eval/wm_imag.py run wmi_trial_stm 140000 12 16 >> results/program_b/wm_stm/trial.log 2>&1; say "trial done"
say "end"
