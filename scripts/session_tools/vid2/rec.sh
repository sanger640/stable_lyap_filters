cd /home/corey/wksp/stable_lyap_filters; source scripts/best_filter_env.sh
export PNP_NOBJ=8 JF_SUFFIX=_C10g RSS_DEVICE=cpu CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 PNP_ARM=chunk
S=/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad
python $S/rec_any.py clut $S/vid2/h_ref.pkl t3:140000 t3:140002 t2:140018 > $S/vid2/h_ref.log 2>&1 &
RSS_IMAG_HEIGHT=0.8 python $S/rec_any.py clut $S/vid2/h_08.pkl t3:140000 t3:140002 t2:140018 > $S/vid2/h_08.log 2>&1 &
python $S/rec_any.py fresh $S/vid2/c_ref.pkl E:140014 D:140010 A:140000 > $S/vid2/c_ref.log 2>&1 &
RSS_CRITIC_ONLY=1 python $S/rec_any.py fresh $S/vid2/c_co.pkl E:140014 D:140010 A:140000 > $S/vid2/c_co.log 2>&1 &
wait; grep -h -E "fail|Error|Trace" $S/vid2/*.log | grep -v -i warn
