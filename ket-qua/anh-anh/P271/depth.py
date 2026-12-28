from audit import *
from data236 import read as ref,words
rows=[['split','depth','query_set','n','valid_name','name_top10','mAP','delta','lo','hi','won','classes','up','down','enter','exit']]
for k in [0,1]:
 p=A/'referent271a'/str(k)
 if not (p/'checksums.json').exists():continue
 m,y,x=read(p);j=np.array(m['indices']);w=words();t=np.array([w.index(c) if c in w else -1 for c in m['names']])[y];a=np.concatenate([np.load(p/f)['tokens'] for f,s in json.loads((p/'checksums.json').read_text())]);hits=(a==t[:,None,None]).any(-1);v=t>=0
 base=x[:,1,0];ap=x[:,1:,0];hard=base<20
 for label,g in [('all',y>=0),('hard',hard),('rest',~hard)]:
  for i in range(7):
   u=(ap[:,i] if i<6 else ap.max(1)); h=(hits[:,i] if i<6 else hits.any(1));z=h[g&v];b=hits[g&v,0]
   r=[k+1,11-i if i<6 else 'any_oracle',label,int(sum(g)),len(z),100*z.mean(),u[g].mean(),*ci(u[g]-base[g],y[g]),sum(z&~b),sum(b&~z)];rows.append(r)
   if i in [0,1,6]:print('depth',r[:3],np.round(r[3:10],3),r[-2:])
if len(rows)>1:table(A/'depth.csv',rows)
