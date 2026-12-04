"""ckfits.txt -> per tag: mean recall / false alarms / rank AUC over the 9 layouts, and plain vs v1nc at matched steps"""
import json, sys
import numpy as np
R = {}
for ln in open(sys.argv[1]):
    p = ln.split(" ", 3)
    if ln.startswith("FIT") and len(p) == 4 and p[3].strip():
        r = list(json.loads(p[3]).values())[0]; R.setdefault(p[2], {})[p[1]] = (r["recall_failures"], r["false_alarm_of_predicted_fail"], r["mixed_rank_auc"])
for t in sorted(R, key=lambda t: (int(t.split("_s")[1]), t)):
    a = np.array(list(R[t].values())); print(t.ljust(14), "layouts", len(a), "recall %.3f  false alarms %.3f  rank AUC %.3f" % tuple(a.mean(0)))
