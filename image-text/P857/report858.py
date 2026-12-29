import numpy as np, csv, json
from pathlib import Path
exec(Path('../P852/report.py').read_text().split('for k in range(2):')[0]);rows=[['split','word','variant','bin','n','p0','p1','AP0','AP1','effect','low','high','same_top_effect']];flow=[['split','word','variant','class','n','dAP','dmap']]
for k in range(2):
 d=np.load(f'p857{k}.npz');p=d['prob'];a=d['ap'].astype(float)*100;y=d['y'];c=d['classes'].tolist();s=d['grp'];t=d['top']
 for j,w in enumerate(json.loads(Path('words.json').read_text())):
  if w not in c: continue
  m=y==c.index(w)
  for r,Z in enumerate(['anchor','action','part','category']):
   b=1+j*8+r;v=p[:,b,j]-p[:,0,j];u=a[:,b]-a[:,0];same=t[:,0]==t[:,b];total=0
   for B,g in [('up',v>0),('down',v<0),('tie',v==0)]:
    f=g&m;eff=ci((u*g)[m],s[m]);total+=eff[0];avg=lambda z:z[f].mean() if f.any() else ''
    row=[k+1,w,Z,B,f.sum(),avg(p[:,0,j]),avg(p[:,b,j]),avg(a[:,0]),avg(a[:,b]),*eff,(u*g*same)[m].mean()];rows.append(row)
    if f.any() and ((w=='snail' and r==0)or(w=='window' and r==2)):print(*row[1:4],np.round(row[4:],4))
   assert abs(u[m].mean()-total)<1e-8
   flows=[]
   for lab,name in enumerate(c):
    h=y==lab;rec=[k+1,w,Z,name,h.sum(),u[h].mean(),u[h].sum()/len(u)];flow.append(rec);flows.append(rec)
   if w=='window' and r==2:print(sorted(flows,key=lambda z:z[-1])[:5])
for f,x in [('bins858',rows),('flows858',flow)]:
 with open(f+'.csv','w',newline='')as g:csv.writer(g).writerows(x)
