import csv,hashlib, numpy as np,sys
from pathlib import Path
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
rows=[]
for k,C in enumerate((25,21)):
 a=np.load(f'p1032{k}.npz');ref=np.load(f'../P930/p931b{k}.npz');y=a['y'];ap=a['ap'][:,0];assert str(a['code'])==sha('p1032.py') and np.array_equal(ref['idx'],a['idx']) and np.array_equal(y,ref['y'])
 e=abs(ap-ref['ap'][:,3]);print(k+1,len(y),100*ap.mean(),'reference error',e.max(),'pool err',a['err'].max(),'sec',a['elapsed']);assert e.max()<1e-5
 if 'pre' in sys.argv:continue
 b=np.load(f'p1033{k}.npz');assert str(b['code'])==sha('p1033.py') and str(b['ref'])==sha(f'p1032{k}.npz') and np.array_equal(b['y'],y)
 print('brackets',b['n'].sum(),'inside',b['inside'].sum(),'AP0',sum(ap==0),'matched AP0',sum((ap==0)&(b['n']>0)),'margins',b['margins'].sum(0)/b['n'].sum())
 for tag,num,key in [('all','n','signed'),('inside','inside','signcut')]:
  m=b[num]>0;t=y[m];n=np.bincount(t,minlength=C);cnt=b[num][m];marg=b[key][m]/cnt[:,None,None,None];J=np.random.default_rng(42).integers(C,size=(10000,C));den=n[J].sum(1)
  def ci(x):
   a=np.bincount(t,x,minlength=C);return [x.mean(),*np.percentile(a[J].sum(1)/den,[2.5,97.5])]
  for i,name in enumerate(('in11','in12','value','invisible')):
   u=marg[:,:,i,:];v=u.mean(1)*100
   for j,d in enumerate(('no_pos','spatial','difference')):
    x=v[:,j] if j<2 else v[:,1]-v[:,0];win=(50+50*u[:,0,j]).mean() if j<2 else None;loss=(50-50*u[:,1,j]).mean() if j<2 else None
    rows.append([k+1,tag,name,d,len(t),win,loss,*ci(x)])
    if tag=='all' or i==3:print(k+1,tag,name,d,len(t),np.round(rows[-1][-3:],3))
if rows:
 with open('results.csv','w',newline='')as f:
  z=csv.writer(f);z.writerow('split sample feature probe nq repair harm net lo hi'.split());z.writerows(rows)
