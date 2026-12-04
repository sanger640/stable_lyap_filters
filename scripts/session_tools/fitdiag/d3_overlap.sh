#!/bin/bash
# D3 overlap (user 2026-11-30 "yes do the overlap"): takes over from d3_chain.sh after the wider transformer's training.
# GPU: big fit + damp, then pg training (background, own log). CPU meanwhile: big replays inside C10g. Then pg tests.
# Real:  d3_overlap.sh <big training PID>
# Smoke: SMOKE=1 D3_DIR=<dir> D3_BIGMODEL=<pt> D3_TINY=<npz> d3_overlap.sh   (CPU, 2 pg steps, 1 episode per layout, tag wmd3smoke)
cd /home/corey/wksp/stable_lyap_filters; export PNP_NOBJ=8 PNP_VARY=1 MUJOCO_GL=egl
O=results/program_b/wm_gso; D=${D3_DIR:-$O/d3}; L=$D/d3_chain.log; mkdir -p $D
W=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/wmi
if [ "${SMOKE:-0}" = 1 ]; then
  BIG=$D3_BIGMODEL; NPG=2; BUN=$O/bundles50k.npz; export WM_PLAY_MAX=20 WM_DEV=cpu; EP="140000 1 1"; FIT="$D3_TINY"; DMP="$D3_TINY"; TAG=wmd3smoke; TO=1500
else
  BIG=$D/wm_big.pt; BUN=$O/bundles500k.npz; EP="140000 12 6"; TAG=wmd3; TO=5400
  FIT="$O/held.npz $O/val.npz $O/trainsub3k.npz"; DMP="$O/trainsub3k.npz $O/val.npz $O/held.npz"
  sv3=$(grep "^v3 s/step" $L | awk '{print $3}'); spg=$(grep "^pg s/step" $L | awk '{print $3}')
  NPG=$(python3 -c "print(int(320000*$sv3/$spg))") || { echo "NO_PG_STEPS" >> $L; exit 1; }
fi
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 30; done
grep -q "saved $BIG" $L 2>/dev/null || [ "${SMOKE:-0}" = 1 ] || { echo TRAIN_big_FAILED >> $L; exit 1; }
[ -f $BIG ] || { echo "NO_BIG_MODEL $BIG" >> $L; exit 1; }
echo "[$(date '+%F %T')] overlap: big tests, pg train $NPG steps on GPU alongside big replays on CPU" >> $L

replays() {  # $1 arch, $2 model
  ( source scripts/best_filter_env.sh; export JF_SUFFIX=_C10g PNP_ARM=chunk WM_ARCH=$1 WMI3_MODEL=/home/corey/wksp/stable_lyap_filters/$2
    [ "${2:0:1}" = / ] && export WMI3_MODEL=$2
    timeout $TO python3 -u $W/wmd3_replay.py ${TAG}_replay_$1 $EP >> $L 2>&1 || echo AE_$1_FAILED >> $L
    PNP_LAYOUTS=t0,t1,t2,t3,t4 timeout $TO python3 -u $W/wmd3_replay.py ${TAG}_replayclut_$1 $EP >> $L 2>&1 || echo CLUT_$1_FAILED >> $L )
}
tests_gpu() {  # $1 arch, $2 model
  WM_ARCH=$1 python3 eval/wm_d3.py fit $2 $FIT >> $L 2>&1 || echo FIT_$1_FAILED >> $L
  WM_ARCH=$1 python3 eval/wm_d3.py damp $2 $DMP >> $L 2>&1 || echo DAMP_$1_FAILED >> $L
}

tests_gpu big $BIG
( WM_ARCH=pg python3 eval/wm_d3.py train $D/wm_pg.pt $NPG $BUN > $D/pg_train.log 2>&1; echo $? > $D/pg_train.rc ) &
PGP=$!
replays big $BIG
echo "[$(date '+%F %T')] big_DONE" >> $L
wait $PGP
if [ "$(cat $D/pg_train.rc)" = 0 ] && [ -f $D/wm_pg.pt ]; then
  echo "[$(date '+%F %T')] pg trained: $(grep '^saved' $D/pg_train.log)" >> $L
  tests_gpu pg $D/wm_pg.pt
  replays pg $D/wm_pg.pt
else
  echo TRAIN_pg_FAILED >> $L
fi
echo "[$(date '+%F %T')] pg_DONE" >> $L
echo D3_DONE >> $L
