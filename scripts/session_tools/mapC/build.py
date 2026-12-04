import json, re, sys, os
D='/tmp/claude-1000/-home-corey-wksp-stable-lyap-filters/a018206d-346e-42b7-885b-47c85817534c/scratchpad/map/v2/'
here=os.path.dirname(os.path.abspath(__file__))
nodes=[]
for f in ['part1.py','part2.py','part3.py']:
    g={}; exec(open(os.path.join(here,f)).read(), g); nodes+=g['N']
inp=json.load(open(D+'in_C.json'))
ids=[n['id'] for n in json.load(open(D+'all_ids.json'))]
cat={m['key'] for m in json.load(open(D+'media_catalog.json'))}
byid={n['id']:n for n in nodes}
assert len(byid)==len(nodes), 'dup'
out=[]; errs=[]
order=["id","title","status","date","summary","question","setup","result","learned","numbers","media","eq","eq_note","task","related","source"]
TASKS={"jenga","knockdown","pour","pnp_ae","clutter","heldout","jars","shelf","tote","wrist","tilt","combo","play","gso","external","edge","none"}
for n0 in inp:
    n=byid.get(n0['id'])
    if not n: errs.append('missing '+n0['id']); continue
    o={k:n[k] for k in order if k in n}
    o['branch']=n0.get('branch'); o['group']=n0.get('group')
    out.append(o)
    for k in ["title","status","date","summary","question","setup","result","learned","numbers","media","task","related","source"]:
        if k not in o: errs.append(f"{o['id']} missing {k}")
    if len(o['title'])>60: errs.append(f"{o['id']} title {len(o['title'])}")
    if len(o['summary'])>170: errs.append(f"{o['id']} summary {len(o['summary'])}")
    if o['status'] not in {"worked","partial","failed","running","next","info"}: errs.append(o['id']+' status')
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}',o['date']): errs.append(o['id']+' date')
    if not (2<=len(o['setup'])<=6): errs.append(f"{o['id']} setup len {len(o['setup'])}")
    if len(o['numbers'])>4: errs.append(o['id']+' numbers>4')
    if len(o['media'])>3: errs.append(o['id']+' media>3')
    for m in o['media']:
        if m not in cat: errs.append(f"{o['id']} media {m}")
    for r in o['related']:
        if r not in ids: errs.append(f"{o['id']} related {r}")
        if r==o['id']: errs.append(o['id']+' self-related')
    if len(o['related'])>4: errs.append(o['id']+' related>4')
    if o['task'] not in TASKS: errs.append(o['id']+' task')
    if 'eq' in o and not o.get('eq_note'): errs.append(o['id']+' eq_note')
    # text checks
    txt=' '.join([o['title'],o['summary'],o['question'],' '.join(o['setup']),o['result'],o['learned'],' '.join(x['label']+' '+x['value'] for x in o['numbers']), o.get('eq_note','')])
    if '—' in txt or '–' in txt: errs.append(o['id']+' dash')
    if re.search(r'label-free',txt,re.I): errs.append(o['id']+' label-free')
    for m in re.finditer(r'fragility',txt):
        if not txt[max(0,m.start()-13):m.start()].lower().endswith('irreversible '): errs.append(o['id']+' bare fragility')
    for code in ['C10g','C100','lfc','lfci','lfck','psel','G-CEM','LSF','ours90','o90','PNP5','JQD1','wm_v2','v4','v2','KONE','VCHK','IRRM','ABL','ACAL','RLAB','LCBFJ','GATE','TAU','h2h','H_L','cbfg','UNISafe-r']:
        if re.search(r'(?<![A-Za-z0-9])'+re.escape(code)+r'(?![A-Za-z0-9])',txt): errs.append(f"{o['id']} code {code}")
print('\n'.join(errs) if errs else 'NO ERRORS')
assert [o['id'] for o in out]==[n['id'] for n in inp]
json.dump(out,open(D+'out_C.json','w'),ensure_ascii=False,indent=1)
print(len(out),'written')
