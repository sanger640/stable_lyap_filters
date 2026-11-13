#!/bin/bash
# PNP5 stage B amendment 2: edits up to 5 cm. labels -> margin-only gates -> stage B gates -> smoke -> registered test, per arm.
cd /home/corey/wksp/stable_lyap_filters; PY=/home/corey/wksp/dp_venv/bin/python; R=results/pnp/wide; mkdir -p $R $R/stageB; L=$R/chain.log
say() { echo "$* $(date)" >> $L; }
step() { say "$N start"; "$@" >> $R/$N.log 2>&1 || { say "$N FAILED"; exit 1; }; say "$N done"; }
ok() { [ "$($PY -c "import json;print(json.load(open('$1'))['$2'])")" = "True" ]; }
m2() { $PY -c "
import json,sys; d=json.load(open('$1')); ok=d['wilcoxon_p_edited_lower']<0.05 and d['all']['fail_share_edited']<d['all']['fail_share_original'] and all(v['fail_share_edited']<=v['fail_share_original'] for v in d['per_config'].values() if v['n'])
print('M2 amendment-9 form:',ok); sys.exit(0 if ok else 1)"; }
go() { $PY -c "
import json,sys; d=json.load(open('$1'))['pooled']; sys.exit(0 if d['filter']['fail']<=d['policy']['fail'] and d['success_diff_pp']>-10 else 1)"; }
export PNP_WIDE=1
N=labels;   PNP_CPU_WORKERS=31 step $PY eval/pnp_chunk.py labels
N=margin;   step $PY eval/pnp_chunk.py margin
N=mgate;    step $PY eval/pnp_chunk.py mgate
N=editgate; PNP_CPU_WORKERS=30 step $PY eval/pnp_chunk.py editgate
cp $R/chunk_editgate.json $R/margin_editgate.json
MARM=0; ok $R/chunk_mgate.json M1 && m2 $R/margin_editgate.json >> $L && MARM=1; say "margin-only 5 cm arm gates: $MARM"
N=value;    step $PY eval/pnp_chunkB.py value
N=vgate;    step $PY eval/pnp_chunkB.py vgate
N=editgateB; PNP_CPU_WORKERS=30 step $PY eval/pnp_chunkB.py editgate
BARM=0; ok $R/stageB/vgate.json V_GATE && ok $R/stageB/editgate.json M2 && BARM=1; say "stage B 5 cm arm gates: $BARM"
[ $MARM = 0 ] && [ $BARM = 0 ] && { say "both arms stopped at the offline gates"; exit 0; }
for PH in smoke:95000:60 test:96000:300; do
  T=${PH%%:*}; S=$(echo $PH | cut -d: -f2); NN=$(echo $PH | cut -d: -f3)
  N=${T}_policy; PNP_ARM=policy step $PY eval/pnp_chunk.py run wide_${T}_policy $S $NN 24
  if [ $MARM = 1 ]; then N=${T}_margin; PNP_ARM=chunk step $PY eval/pnp_chunk.py run wide_${T}_margin $S $NN 6
    N=${T}_margin_cmp; step $PY eval/pnp_chunk.py compare wide_${T}_policy wide_${T}_margin ${T}_margin_vs_policy
    [ $T = smoke ] && { go $R/smoke_margin_vs_policy.json || { MARM=0; say "margin-only 5 cm smoke NO-GO"; }; }; fi
  if [ $BARM = 1 ]; then N=${T}_stageB; PNP_ARM=chunk step $PY eval/pnp_chunkB.py run wide_${T}_stageB $S $NN 6
    N=${T}_stageB_cmp; step $PY eval/pnp_chunkB.py compare wide_${T}_policy wide_${T}_stageB ${T}_stageB_vs_policy
    [ $T = smoke ] && { go $R/stageB/smoke_stageB_vs_policy.json || { BARM=0; say "stage B 5 cm smoke NO-GO"; }; }; fi
  # the 1 cm margin-only reference on the same seeds (default mode, its own rollouts folder)
  N=${T}_ref; say "$N start"; ( unset PNP_WIDE; PNP_ARM=policy $PY eval/pnp_chunk.py run ref_${T}_policy $S $NN 24; PNP_ARM=chunk $PY eval/pnp_chunk.py run ref_${T}_margin1cm $S $NN 6; $PY eval/pnp_chunk.py compare ref_${T}_policy ref_${T}_margin1cm ref_${T}_margin1cm_vs_policy ) >> $R/$N.log 2>&1; say "$N done"
  [ $MARM = 0 ] && [ $BARM = 0 ] && { say "no arm left after $T"; exit 0; }
done
say "chain done"
