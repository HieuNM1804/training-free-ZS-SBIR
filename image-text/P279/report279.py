from audit import *
rows=[['split','group','n','choice','sign','depth','fraction','lo','hi','fraction_above_half']]
for k in [0,1]:
 p=A/'support279a'/str(k)
 if not(p/'checksums.json').exists():continue
 m,y,x=read(p);a,b,u=read(A.parent/f'P261/word261a/{k}');assert np.array_equal(y,b) and all(m[i]==a[i] for i in ['psha','qsha','model','indices','gallery']) and np.max(abs(x[:,:,0]-u[:,:,0]))<.001
 v=np.concatenate([np.load(p/f)['depth']for f,h in json.loads((p/'checksums.json').read_text())]);assert v.shape==(len(y),2,32,3)
 z=x[:,5:,0];j=np.arange(len(y));win=z.argmax(1);eligible=z.max(1)>x[:,1,0]+20
 for name,g in [('all',y>=0),('correctable',eligible),('low',x[:,1,0]<20)]:
  for w,idx in [('best',win),('first',j*0)]:
   for sign,r in [('positive',0),('negative',1)]:
    for col,dep in enumerate([1,32,256]):
     q=v[j,r,idx,col][g];row=[k+1,name,g.sum(),w,sign,dep,*ci(q,y[g])[:3],np.mean(q>=.5)];rows.append(row)
     if name=='correctable' and w=='best':print(*row[:6],np.round(row[6:],4))
if len(rows)>1:table(A/'support.csv',rows)
