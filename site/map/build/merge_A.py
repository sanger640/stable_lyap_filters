import json, re, sys
sys.path.insert(0, '.')
from build_A1 import N1
from build_A2 import N2
out = N1 + N2
inp = json.load(open('in_A.json'))
ids = {x['id'] for x in json.load(open('all_ids.json'))}
media = {x['key'] for x in json.load(open('media_catalog.json'))}
assert [n['id'] for n in out] == [n['id'] for n in inp], 'id/order mismatch'
req = ['id','title','status','date','summary','question','setup','result','learned','numbers','media','task','related','source']
tasks = set('jenga knockdown pour pnp_ae clutter heldout jars shelf tote wrist tilt combo play gso external edge none'.split())
bad_codes = re.compile(r'\b(C10g|C100g|lfc000|lfck000|lfcj000|lfci000|PNP5|JQD1|wm_v2|CF[123]|GATE[23]|NSI3?|ours90|o90|IRRM|MASK1|NM1|G0|XFER1|SEED1|VIS1|TAU1|RNG1|SOS1|IFD1|HZN1|GFX1|GFCL1|AMT1|MIP1|H2H\d|psel|ABL\d|ACAL1|LCBFJ1|v4b?|model_\w+|value_\w+|hmf|monrep|s2s|lflsf|LF\d|A2|H3)\b')
changes = []
for o, i in zip(out, inp):
    for k in req: assert k in o, (o['id'], k)
    assert len(o['title']) <= 60, (o['id'], len(o['title']))
    assert len(o['summary']) <= 170, (o['id'], len(o['summary']), o['summary'])
    assert o['status'] in ('worked','partial','failed','running','next','info')
    assert re.fullmatch(r'\d{4}-\d{2}-\d{2}', o['date'])
    assert o['task'] in tasks, o['id']
    assert 0 <= len(o['media']) <= 3 and all(m in media for m in o['media']), o['id']
    assert len(o['related']) <= 4 and all(r in ids and r != o['id'] for r in o['related']), (o['id'], [r for r in o['related'] if r not in ids])
    assert len(o['numbers']) <= 4
    assert 3 <= len(o['setup']) <= 6 or o['id'] in (), (o['id'], len(o['setup']))
    if 'eq' in o: assert o.get('eq_note'), o['id']
    text = ' '.join([o['title'], o['summary'], o['question'], ' '.join(o['setup']), o['result'], o['learned'], ' '.join(n['label']+' '+n['value'] for n in o['numbers']), o.get('eq_note','')])
    for m in bad_codes.finditer(text): print('CODE', o['id'], m.group(0))
    if re.search(r'label-free', text, re.I): print('LABELFREE', o['id'])
    if '—' in text or '–' in text: print('DASH', o['id'])
    for m in re.finditer(r'(\w+\s+)?fragility', text, re.I):
        if not (m.group(1) or '').lower().startswith('irreversible'): print('FRAG', o['id'], m.group(0))
    if o['status'] != i['status']: changes.append((o['id'], i['status'], o['status']))
    if o['date'] != i['date']: print('DATE', o['id'], i['date'], '->', o['date'])
json.dump(out, open('out_A.json','w'), indent=1, ensure_ascii=False)
print(len(out), 'written'); print('status changes:', changes)
