import zipfile, csv, re, json
with open('rank_audit.csv','w',encoding='utf8',newline='') as out:
 w=csv.writer(out);w.writerow(['split','probe','mode','max_score_abs','raw','mapped','delta'])
 for i in (1,2):
  with zipfile.ZipFile(f'ph1065a-{i}.zip') as z:
   for n in z.namelist():
    if not re.search('/proof/[0-5]-[0-2].json$',n):continue
    for name,check in json.loads(z.read(n))['checks'].items():
     assert check['passed'] and check['max_abs']<=1e-6
     for kind in ('native','aligned'):
      if not check[kind]['exact']:
       print(i,n,name,kind,check[kind])
       w.writerow([i,n,name,check['max_abs'],check['raw']['affected'],check['kd']['affected'],json.dumps({kind:check[kind]})])
