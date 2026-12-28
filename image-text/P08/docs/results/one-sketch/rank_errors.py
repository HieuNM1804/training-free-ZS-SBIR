from pathlib import Path as P
import numpy as np,hashlib,json,sys,csv
r=P(__file__).parent;o=r/sys.argv[1];s=json.loads((o/'summary.json').read_bytes())
assert hashlib.sha256((o/'paired.npz').read_bytes()).hexdigest()==s['paired_sha256']
z=np.load(o/'paired.npz');m=list(z['modes']);c=z['class_ids'];h=z['hits200'];a=z['ap_all'].astype(float)*100;p=z['p100']*100
assert len(set(z['sketches']))==s['queries'] and s['split']=='sketchy_1' and len(z['classes'])==25
assert len(m)==49 and len(c)==(14179 if s['full'] else 1000)
rows=[]
for i,name in [(-1,'ALL')]+list(enumerate(z['classes'])):
 I=np.ones(len(c),bool) if i<0 else c==i
 for j,b in enumerate(m):
  ref=1+(j-1)//16*16 if j else 0
  for k in sorted({0,ref}):
   d=a[:,j]-a[:,k];H=h[:,j]-h[:,k];n=lambda t:int((I&t).sum());avg=lambda t:round(float(t[I].mean()),4)
   row=dict(category=name,mode=b,ref=m[k],N=int(I.sum()),AP=avg(a[:,j]),P100=avg(p[:,j]),hits200=avg(h[:,j]),none=n(h[:,j]==0),saved=n((h[:,k]==0)&(h[:,j]>0)),lost=n((h[:,k]>0)&(h[:,j]==0)),still_empty=n((h[:,k]==0)&(h[:,j]==0)),head_only=n((p[:,j]>=90)&(a[:,j]<50)),upAP_downHits=n((d>0)&(H<0)),downAP_upHits=n((d<0)&(H>0)),deltaAP=avg(d),deltaHits=avg(H))
   rows.append(row)
   if i<0 and j in (0,1,17,19,33,35):print(*row.values())
   if i>=0 and j==17 and k==0 and row['lost']>=5:print('new zeros',name,row['lost'])
with (o/'rank_errors.csv').open('w',newline='',encoding='utf-8-sig') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
