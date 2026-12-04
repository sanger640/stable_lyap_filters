import sys, urllib.request, xml.etree.ElementTree as ET, json, time
ids=sys.argv[1].split(',')
ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
out={}
for i in range(0,len(ids),20):
    time.sleep(2)
    url="https://export.arxiv.org/api/query?id_list="+",".join(ids[i:i+20])+"&max_results=100"
    root=ET.fromstring(urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 bibcheck'}),timeout=60).read())
    for e in root.findall('a:entry',ns):
        aid=e.find('a:id',ns).text.split('/abs/')[-1].split('v')[0]
        out[aid]={'title':' '.join(e.find('a:title',ns).text.split()),'authors':[a.find('a:name',ns).text for a in e.findall('a:author',ns)],'year':e.find('a:published',ns).text[:4]}
    time.sleep(8)
json.dump(out,open('meta.json','w'),indent=1)
print(len(out),'of',len(ids)); print(set(ids)-set(out))
