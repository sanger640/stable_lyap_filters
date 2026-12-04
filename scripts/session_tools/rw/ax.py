import sys, urllib.request, xml.etree.ElementTree as ET, json, time
ids = sys.argv[1].split(',')
ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
out=[]
for i in range(0,len(ids),40):
    chunk=ids[i:i+40]
    url="https://export.arxiv.org/api/query?id_list="+",".join(chunk)+"&max_results=100"
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 bibcheck'})
    xml=urllib.request.urlopen(req,timeout=60).read()
    root=ET.fromstring(xml)
    for e in root.findall('a:entry',ns):
        d={'id':e.find('a:id',ns).text.split('/abs/')[-1],
           'title':' '.join(e.find('a:title',ns).text.split()),
           'authors':[a.find('a:name',ns).text for a in e.findall('a:author',ns)],
           'published':e.find('a:published',ns).text[:10]}
        for t in ['journal_ref','comment','doi']:
            x=e.find('x:'+t,ns)
            if x is not None: d[t]=' '.join(x.text.split())
        out.append(d)
    time.sleep(3)
for d in out:
    au=d['authors']
    print(f"{d['id']} | {d['title']} | {'; '.join(au[:6])}{' +%d'%(len(au)-6) if len(au)>6 else ''} | {d['published']} | J:{d.get('journal_ref','')} | C:{d.get('comment','')[:150]}")
