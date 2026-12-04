import json,sys,urllib.request,urllib.parse
for q in sys.argv[1:]:
    u='https://api.crossref.org/works?rows=3&query.bibliographic='+urllib.parse.quote(q)
    try:
        d=json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'refcheck/0.1'}),timeout=40))
    except Exception as e:
        print('ERR',q,e);continue
    print('###',q)
    for it in d['message']['items']:
        au='; '.join((a.get('given','')+' '+a.get('family','')).strip() for a in it.get('author',[]))
        print('  ',it.get('title',[''])[0],'|',it.get('container-title',[''])[0] if it.get('container-title') else '','|',it.get('volume',''),it.get('issue',''),it.get('page',''),it.get('article-number',''),'|',(it.get('published') or it.get('issued'))['date-parts'],'|',au,'|',it.get('DOI'))
