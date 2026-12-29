from audit import *
rows=[['ext','gallery','event','mean','lo','hi','wins','classes','up','down']];gate=[]
for k in range(2):
 z=np.load(A.parent/'P698'/f'p705{k}.npz');p=np.load(A.parent/'P698'/f'p700{k}.npz');w=z['w'].astype(int);y=z['y'];ii=np.arange(len(y));assert np.array_equal(y,p['y']) and np.array_equal(z['idx'],p['idx']);v=p['v'][:,:2,:,0].astype(float)*100;full=p['full'].astype(float)*100
 for name,pairs in [('halves',[(v[:,0],v[:,1]),(v[:,1],v[:,0])]),('full',[(full,full)])]:
  folds=[]
  for a,b in pairs:
   sel=np.zeros((len(y),3),int)
   for c in np.unique(y):
    m=ii[y==c];words,inv,cnt=np.unique(w[m].flatten(),return_inverse=True,return_counts=True);u=inv.reshape(-1,32);val=np.zeros(len(cnt));val[inv]=a[m,1:].flatten();assert np.array_equal(val[u],a[m,1:]);gain=(a[m,1:]-a[m,:1]).clip(0);tot=np.bincount(inv,gain.flatten(),minlength=len(val));best=tot.argmax()
    for j,i in enumerate(m):
     r=u[j];n=cnt.copy();n[r]-=1;d=tot.copy();d[r]-=gain[j];d[n==0]=-np.inf;order=np.lexsort((words,-n,-val));g=[order[n[order]>0][0],np.lexsort((words,-val,-n,-d))[0],best];sel[i]=[np.flatnonzero(r==t)[0]+1 if t in r else 0 for t in g]
   base=b[:,0];chosen=np.where(a[ii[:,None],sel]>a[:,:1],b[ii[:,None],sel],base[:,None]);old,new,upper=chosen.T;oracle=b[ii,a.argmax(1)];hit=sel[:,1]>0
   folds.append(np.stack([100*(sel[:,0]>0),100*hit,old-base,new-base,new-old,oracle-base,(oracle-base)*~hit,(oracle-new)*hit,upper-base]))
  v=np.mean(folds,axis=0);assert abs(v[3]+v[6]+v[7]-v[5]).max()<1e-9
  if name=='full':assert v[8].mean()<=v[5].mean()+1e-9
  for tag,t in zip(['old_coverage','coverage','P709','weighted','gain','oracle','absence','residual','upper_full_selection'],v):
   row=[k+1,name,tag,*ci(t,y)];rows.append(row);print(*row[:3],np.round(row[3:6],5))
   if name=='halves' and tag=='gain':gate.append(row[4]>0 and v[3].mean()>=max(4,.5*v[5].mean()))
  if name=='halves':
   with open(A/'results709.csv',encoding='utf-8-sig') as file:prev={r['event']:float(r['estimate']) for r in csv.DictReader(file) if r['ext']==str(k+1) and r['order']=='KD'}
   assert abs(v[2].mean()-prev['optional'])<1e-9 and abs(v[5].mean()-prev['query'])<1e-9
print('gate',gate);table(A/'results710.csv',rows)
