import sys, urllib.request, urllib.parse, xml.etree.ElementTree as ET, time
ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
for q in sys.argv[1:]:
    url="https://export.arxiv.org/api/query?search_query="+urllib.parse.quote(q)+"&max_results=3"
    req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 bibcheck'})
    root=ET.fromstring(urllib.request.urlopen(req,timeout=60).read())
    print("##",q)
    for e in root.findall('a:entry',ns):
        au=[a.find('a:name',ns).text for a in e.findall('a:author',ns)]
        c=e.find('x:comment',ns); j=e.find('x:journal_ref',ns)
        print("  ",e.find('a:id',ns).text.split('/abs/')[-1],'|',' '.join(e.find('a:title',ns).text.split()),'|','; '.join(au[:5]),'|',e.find('a:published',ns).text[:10],'|',(' '.join(c.text.split())[:120] if c is not None else ''),'|',(j.text if j is not None else ''))
    time.sleep(3)
