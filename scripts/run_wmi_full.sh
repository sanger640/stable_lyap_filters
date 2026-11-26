#!/bin/bash
# WM-imagination full test (pnp_protocol state_filter_v2 wm_imagination, test): A-E and clutter, dev seeds 140000-140199, 1000 each, local CPU pool.
# After both sets, touches results/program_b/wm_play/WM_RUN_DONE, which releases the queued no-play ablation (scripts/run_c10s0.sh).
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python
source scripts/best_filter_env.sh; export PNP_ARM=chunk MUJOCO_GL=egl PNP_NOBJ=8 JF_SUFFIX=_C10g WMI_RUN=1 PYTHONUNBUFFERED=1
echo "start $(date)"
$PY eval/wm_imag.py run wmi_fresh_C10g 140000 200 16 >> logs/wmi_full.log 2>&1; echo "fresh done $(date)"
PNP_LAYOUTS=t0,t1,t2,t3,t4 $PY eval/wm_imag.py run wmi_clut_C10g 140000 200 16 >> logs/wmi_full.log 2>&1; echo "clut done $(date)"
touch results/program_b/wm_play/WM_RUN_DONE; echo "end $(date)"
