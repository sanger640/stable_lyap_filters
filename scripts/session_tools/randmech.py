import json, sys, numpy as np
for tag in sys.argv[1:]:
    fl = ed = z = n = 0; kb = []
    for line in open(f'results/pnp/rss_cluster/{tag}.jsonl'):
        r = json.loads(line); n += 1
        for c in r['log']:
            for k in c['checks']:
                if 'ibe_wrong' in k and k['ibe_wrong'] > 0:
                    fl += 1
                    if k.get('edited'): ed += 1; kb.append(k.get('tr_kbest', 0)); z += k.get('tr_kbest', 0) == 0
    kb = np.array(kb)
    print(f"{tag:28s} flagged/ep {fl/n:.2f}  edited/ep {ed/n:.2f}  edits reaching 0 of 8 {z/max(ed,1):.0%}  mean copies left {kb.mean():.2f}")
