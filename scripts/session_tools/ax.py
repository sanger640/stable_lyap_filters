import sys,time,urllib.request,urllib.parse,xml.etree.ElementTree as ET
ns={'a':'http://www.w3.org/2005/Atom','x':'http://arxiv.org/schemas/atom'}
for q in [l.strip() for l in open(sys.argv[1]) if l.strip()]:
    time.sleep(3)
    u="https://export.arxiv.org/api/query?max_results=2&search_query="+urllib.parse.quote('ti:"%s"'%q)
    r=ET.fromstring(urllib.request.urlopen(u,timeout=40).read())
    print('=== ',q)
    for e in r.findall('a:entry',ns):
        print('  ',e.find('a:id',ns).text, ' '.join(e.find('a:title',ns).text.split()))
        print('     ', [a.find('a:name',ns).text for a in e.findall('a:author',ns)])
        for t in ['x:journal_ref','x:comment']:
            v=e.find(t,ns)
            if v is not None: print('     ',t,' '.join(v.text.split()))
