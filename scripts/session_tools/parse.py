import re,sys
t=open(sys.argv[1]).read()
for e in t.split('<entry>')[1:]:
    i=re.search(r'<id>(.*?)</id>',e).group(1); ti=' '.join(re.search(r'<title>(.*?)</title>',e,re.S).group(1).split())
    au=re.findall(r'<name>(.*?)</name>',e); pub=re.search(r'<published>(.*?)</published>',e).group(1)
    jr=re.findall(r'<arxiv:(journal_ref|comment)[^>]*>(.*?)</arxiv',e,re.S)
    print(i,'|',ti,'|',pub,'|','; '.join(au), '|', jr)
    if len(sys.argv)>2:
        s=re.search(r'<summary>(.*?)</summary>',e,re.S).group(1); print('   ',' '.join(s.split())[:2000])
    print()
