import json, sys, collections
sys.path.insert(0, 'eval')
from rss_analyze import v2
for tag in sys.argv[1:]:
    C = collections.Counter(); n = 0
    for line in open(f'results/pnp/rss_cluster/{tag}.jsonl'):
        r = json.loads(line)
        if not v2(r): continue
        n += 1; log = r['log']
        fc = next((i for i, c in enumerate(log) if c.get('fail0')), len(log))
        win = log[max(0, fc - 2):fc]
        ch = [k for c in win for k in c['checks']]
        im = [k for k in ch if 'ibe_wrong' in k]
        if not im: cat = 'critic passed (no imagination)'
        elif any(k.get('edited') for k in im):
            kb = [k.get('tr_kbest', 0) for k in im if k.get('edited')]
            cat = 'edited, reached 0 of 8' if max(kb) == 0 else 'edited, still >=1 of 8'
        elif all(k.get('cleared') for k in im): cat = 'imagined, cleared 0 of 8'
        else: cat = 'imagined, >=1 but no change found'
        C[cat] += 1
    print(tag, n, dict(C.most_common()))
