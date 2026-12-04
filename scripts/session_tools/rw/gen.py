import json, re
m=json.load(open('meta.json'))
TEX={'á':"{\\'a}",'ç':'{\\c{c}}','ö':'{\\"o}','é':"{\\'e}",'í':"{\\'i}",'ü':'{\\"u}','ò':'{\\`o}'}
def tex(s): return ''.join(TEX.get(c,c) for c in s)
PROPER={'Hamilton-Jacobi','Markov','Bayesian','Jenga','Lyapunov','Newtonian','Gaussian','DINOv2','Dreamer','Monte','Carlo','AI'}
def ptitle(t):
    out=[]
    for w in t.split(' '):
        core=re.sub(r'[^\w\-]','',w)
        if core and (any(c.isupper() for c in core[1:]) or any(c.isdigit() for c in core) and any(c.isalpha() for c in core) or core in PROPER or core.split('-')[0] in PROPER):
            out.append('{'+w+'}')
        else: out.append(w)
    return tex(' '.join(out))
def nm(a):
    p=a.split(' ')
    return f"{p[-1]}, {' '.join(p[:-1])}" if len(p)>1 else a
VEN={'RSS':'Robotics: Science and Systems','CoRL':'Conference on Robot Learning','ICRA':'IEEE International Conference on Robotics and Automation (ICRA)','IROS':'IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)','NeurIPS':'Advances in Neural Information Processing Systems','ICML':'International Conference on Machine Learning','ICLR':'International Conference on Learning Representations','L4DC':'Learning for Dynamics and Control Conference (L4DC)','CDC':'IEEE Conference on Decision and Control (CDC)','ECC':'European Control Conference (ECC)','AAAI':'AAAI Conference on Artificial Intelligence','CVPR':'IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)','ECCV':'European Conference on Computer Vision (ECCV)'}
# key: (arxiv, kind, extra)  kind: misc | conf:<VEN> | jour:<journal>
S=[
('ames2017control','1609.06408','jour:IEEE Transactions on Automatic Control',dict(volume='62',number='8',pages='3861--3876',year='2017')),
('ames2019control','1903.11199','conf:ECC',dict(pages='3420--3431',year='2019')),
('bansal2017hamilton','1709.07523','conf:CDC',dict(pages='2242--2253',year='2017')),
('hsu2024safety','2309.05837','jour:Annual Review of Control, Robotics, and Autonomous Systems',dict(volume='7',pages='47--72',year='2024')),
('hsu2021safety','2112.12288','conf:RSS',dict(year='2021')),
('hsu2023sim','2201.08355','jour:Artificial Intelligence',dict(volume='314',pages='103811',year='2023')),
('hsu2023isaacs','2212.03228','conf:L4DC',dict(year='2023',series='Proceedings of Machine Learning Research',volume='211')),
('alshiekh2018safe','1708.08611','conf:AAAI',dict(year='2018')),
('wabersich2021predictive','1812.05506','jour:Automatica',dict(volume='129',pages='109597',year='2021')),
('thananjeyan2021recovery','2010.15920','jour:IEEE Robotics and Automation Letters',dict(volume='6',number='3',pages='4915--4922',year='2021')),
('srinivasan2020learning','2010.14603','misc',{}),
('nakamura2025generalizing','2502.00935','conf:RSS',dict(year='2025')),
('seo2025uncertainty','2505.00779','conf:CoRL',dict(year='2025')),
('nakamura2026latentcbf','2511.18606','conf:L4DC',dict(year='2026',series='Proceedings of Machine Learning Research',volume='331',pages='145--168')),
('agrawal2026anysafe','2509.19555','conf:ICRA',dict(year='2026',pages='13622--13629')),
('kim2025how','2510.06492','misc',{}),
('zhou2025dinowm','2411.04983','conf:ICML',dict(year='2025',series='Proceedings of Machine Learning Research',volume='267')),
('huang2024safedreamer','2307.07176','conf:ICLR',dict(year='2024')),
('thomas2021safe','2202.07789','conf:NeurIPS',dict(year='2021')),
('cao2026when','2609.34300','misc',{}),
('knoedler2026sim2cbf','2611.22954','misc',{}),
('wang2026manidreams','2603.18336','misc',{}),
('johansson2025safety','2509.12674','misc',{}),
('jin2026learning','2601.02686','misc',{}),
('moroncelli2026certify','2611.19047','misc',{}),
('ahmed2026tailsafe','2605.01195','misc',{}),
('lou2026safeloop','2609.26313','conf:IROS',dict(year='2026')),
('zheng2026contactguard','2608.13438','misc',{}),
('seligmann2026vlafail','2606.21386','conf:CoRL',dict(year='2026')),
('seo2026stressdream','2606.00267','conf:CoRL',dict(year='2026')),
('esteban2026surprising','2605.03290','misc',{}),
('liu2026simpact','2512.05955','conf:CVPR',dict(year='2026')),
('fromm2016physics','1603.00652','conf:IROS',dict(year='2016',pages='915--922')),
('ciftci2026where','2610.17709','conf:CoRL',dict(year='2026')),
('hamrick2017metacontrol','1705.02670','conf:ICLR',dict(year='2017')),
('lerer2016learning','1603.01312','conf:ICML',dict(year='2016',series='Proceedings of Machine Learning Research',volume='48')),
('groth2018shapestacks','1804.08018','conf:ECCV',dict(year='2018')),
('janner2019reasoning','1812.10972','conf:ICLR',dict(year='2019')),
('amodei2016concrete','1606.06565','misc',{}),
('krakovna2018penalizing','1806.01186','misc',{}),
('krakovna2020avoiding','2010.07877','conf:NeurIPS',dict(year='2020')),
('eysenbach2018leave','1711.06782','conf:ICLR',dict(year='2018')),
('grinsztajn2021there','2106.04480','conf:NeurIPS',dict(year='2021')),
('xie2022when','2210.10765','conf:NeurIPS',dict(year='2022')),
('agia2024unpacking','2410.04640','conf:CoRL',dict(year='2024')),
('xu2025can','2503.08558','conf:RSS',dict(year='2025')),
('romer2025failure','2510.09459','conf:NeurIPS',dict(year='2025')),
('gu2025safe','2506.09937','conf:NeurIPS',dict(year='2025')),
('ren2023robots','2307.01928','conf:CoRL',dict(year='2023')),
('nakamoto2024steering','2410.13816','conf:CoRL',dict(year='2024')),
('kwok2025robomonkey','2506.17811','conf:CoRL',dict(year='2025',series='Proceedings of Machine Learning Research',volume='305')),
('wu2025foresight','2502.01828','conf:RSS',dict(year='2025')),
('wang2025inference','2411.16627','conf:ICRA',dict(year='2025',pages='15626--15633')),
('ramos2019bayessim','1906.01728','conf:RSS',dict(year='2019')),
('tiboni2023dropo','2201.08434','jour:Robotics and Autonomous Systems',dict(volume='166',pages='104432',year='2023')),
('mehta2020active','1904.04762','conf:CoRL',dict(year='2020',series='Proceedings of Machine Learning Research',volume='100')),
('chebotar2019closing','1810.05687','conf:ICRA',dict(year='2019',pages='8973--8979')),
('yu2017preparing','1702.02453','conf:RSS',dict(year='2017')),
('kumar2021rma','2107.04034','conf:RSS',dict(year='2021')),
('heiden2022probabilistic','2109.08815','conf:ICRA',dict(year='2022',pages='3638--3645')),
('memmel2024asid','2404.12308','conf:ICLR',dict(year='2024')),
('torne2024reconciling','2403.03949','conf:RSS',dict(year='2024',authors=['Marcel Torne Villasevil','Anthony Simeonov','Zechu Li','April Chan','Tao Chen','Abhishek Gupta','Pulkit Agrawal'])),
('abouchakra2026realissim','2504.03597','conf:ICRA',dict(year='2026',pages='20542--20549')),
('wang2026phys2real','2510.11689','conf:ICRA',dict(year='2026')),
('lynch2020learning','1903.01973','conf:CoRL',dict(year='2020',series='Proceedings of Machine Learning Research',volume='100')),
('yin2026playworld','2603.09030','misc',{}),
('balaji2026oopsieverse','2606.31993','conf:RSS',dict(year='2026')),
('huang2026safemanip','2605.12386','misc',{}),
('hu2025vlsa','2512.11891','misc',dict(note_extra='Accepted at IROS 2026 (per arXiv comment)')),
('zhang2025safevla','2503.03480','conf:NeurIPS',dict(year='2025')),
('sermanet2025generating','2503.08663','misc',{}),
]
T={'2202.11762':None}
out=[]
for key,aid,kind,ex in S:
    md=m[aid]
    au=ex.pop('authors',md['authors'])
    title=md['title']
    f={'author':' and '.join(tex(nm(a)) for a in au),'title':'{'+ptitle(title)+'}'}
    note_extra=ex.pop('note_extra',None)
    if kind=='misc':
        typ='misc'; f.update(year=md['year'],eprint=aid,archivePrefix='arXiv',note='arXiv:'+aid+(('. '+note_extra) if note_extra else ''))
    elif kind.startswith('conf:'):
        typ='inproceedings'; f['booktitle']=VEN[kind[5:]]; f.update(ex); f['note']='arXiv:'+aid
    else:
        typ='article'; f['journal']=kind[5:]; f.update(ex); f['note']='arXiv:'+aid
    body=',\n'.join(f'  {k} = {{{v}}}' if k!='title' else f'  title = {v}' for k,v in f.items())
    out.append(f'@{typ}{{{key},\n{body}\n}}')
open('arxiv_entries.bib','w').write('\n\n'.join(out)+'\n')
print(len(out))
