from pathlib import Path as P
import csv, numpy as np, json,hashlib
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[];labels=['A','ABA-first','ABA-last','BA-last','B-vs-ABA','subset','perm','add']
for k in (0,1):
 a=np.load(f'p1017{k}.npz');c=np.load(f'p1017c{k}.npz');v=c['results'];g=json.loads(str(a['guards']));assert len(g)==5 and all(t['files']==t['two']=='denied' for t in g)
 assert str(a['code'])==sha('p1017.py') and str(c['code'])==sha('p1017c.py') and str(c['ref'])==sha(f'p1017{k}.npz') and str(a['ref'])==sha(f'../P1014/p1014{k}.npz')
 print(k+1,a['elapsed'],v);print('max AP deviation',max(abs(v[v[:,5]>=0,4]-v[v[:,5]>=0,5])))
 for l,row in zip(labels,v):rows.append([k+1,l,*row])
with P('audit1017.csv').open('w',newline='')as h:
 w=csv.writer(h);w.writerow('split trial score_max reversal_max top200_set_diff top200_pos_diff AP reference_AP perm_top200_set_diff'.split());w.writerows(rows)
