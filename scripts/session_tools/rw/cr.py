import sys, urllib.request, urllib.parse, json, time
for q in sys.argv[1:]:
    url="https://api.crossref.org/works?rows=3&select=DOI,title,author,container-title,volume,issue,page,issued,type&query.bibliographic="+urllib.parse.quote(q)
    req=urllib.request.Request(url,headers={'User-Agent':'bibcheck/0.1'})
    d=json.load(urllib.request.urlopen(req,timeout=60))
    print("##",q)
    for it in d['message']['items']:
        au='; '.join((a.get('given','')+' '+a.get('family','')).strip() for a in it.get('author',[]))
        print('  ',it.get('DOI'),'|',(it.get('title') or [''])[0],'|',au[:200],'|',(it.get('container-title') or [''])[0],'|',it.get('volume',''),it.get('issue',''),it.get('page',''),'|',it.get('issued',{}).get('date-parts'),'|',it.get('type'))
    time.sleep(1)
