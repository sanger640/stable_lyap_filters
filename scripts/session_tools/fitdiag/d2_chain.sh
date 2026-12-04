#!/bin/bash
# D2 + D2b (pnp_protocol state_filter_v2 wm_gso.fit_diagnosis)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1; F=results/program_b/wm_gso/fitdiag; L=$F/d2_chain.log
echo "[$(date '+%F %T')] start" > $L
( python3 eval/wm_fitdiag.py sens 1200 12 $F/d2b_sens.json > $F/d2b.log 2>&1 && echo "[$(date '+%F %T')] D2B_DONE" >> $L || echo D2B_FAILED >> $L ) &
for U in 4 10; do
  python3 eval/wm_fitdiag.py overfit $F/d2_u$U.pt 40000 $U results/program_b/wm_gso/trainsub3k.npz >> $L 2>&1 || { echo D2_U${U}_FAILED >> $L; continue; }
  python3 eval/wm_fitdiag.py damp $F/d2_u$U.pt results/program_b/wm_gso/trainsub3k.npz results/program_b/wm_gso/val.npz >> $L 2>&1
  python3 eval/wm_v3.py fit $F/d2_u$U.pt results/program_b/wm_gso/trainsub3k.npz results/program_b/wm_gso/val.npz >> $L 2>&1
done
wait; echo "[$(date '+%F %T')] D2_DONE" >> $L
