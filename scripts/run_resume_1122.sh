#!/bin/bash
# 2026-11-22: the matched-compute 10-layout control (_C10g) crashed at ~1k updates with a CUDA illegal memory access, at the same time as a video render on the
# same GPU. Re-run it alone, after the boundary-restart run (PID 876035), then the smooth-edit evaluations. Strict sequence: one GPU / eval job at a time.
cd /home/corey/wksp/stable_lyap_filters; L=results/pnp/vary/state/chain2.log
while kill -0 876035 2>/dev/null; do sleep 60; done
echo "C10g retry (after CUDA crash) $(date)" >> $L
bash <(sed '/kill -0/d' scripts/run_c10g.sh)
bash <(sed '/kill -0/d' scripts/run_smooth.sh)
