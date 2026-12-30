from pathlib import Path as P
import numpy as np,hashlib,csv
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];lines=[];passed=True
for k,C in enumerate((25,21)):
 a=np.load(f'p1022{k}.npz');b=np.load(f'../P1018/p1018b{k}.npz');y=a['y'];n=np.bincount(y);x=a['out'];m=a['part'];z=np.arange(49);r=np.maximum(abs(z//7-3),abs(z%7-3))
 assert a['code']==sha('p1022.py') and a['ref']==sha(f'../P930/p931b{k}.npz') and len(n)==C and (n==40).all() and np.array_equal(a['idx'],b['idx']) and np.array_equal(y,b['y']) and np.isfinite(x).all()
 assert m.shape==(10,49) and np.all(m[:,24]==0) and np.all(m[:,r>0].sum(0)==5) and all(np.all(m[:,r==i].sum(1)==4*i) for i in range(1,4))
 err=abs(x[:,:,:4]-b['out'][:,:,:4]).max();print('split',k+1,'sec',float(a['elapsed']),'max error',err,max(a['err']));assert max(err,max(a['err']))<1e-5
 sel=np.random.default_rng(42).integers(C,size=(10000,C))
 for j,cut in enumerate(['all','200']):
  A=x[:,j,2:,0].astype(float).reshape(len(y),5,2,2).mean(axis=2)*100
  for size,T in [('25',A[:,:,0]),('24',A[:,:,1]),('avg',A.mean(2))]:
   D=T[:,1:]-T[:,:1];d=D.mean(1);u=np.bincount(y,d);lo,hi=np.percentile(u[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);ds=D.mean(0);rows.append([k+1,cut,size,T[:,0].mean(),T[:,1:].mean(),d.mean(),lo,hi,*ds])
   if k==j:
    passed &= lo>0 and ds.min()>0
    line=f'|Ext-{k+1} @{cut}|{size}|{T[:,0].mean():.3f}|{T[:,1:].mean():.3f}|{d.mean():+.3f} [{lo:.3f}, {hi:.3f}]|{ds.min():+.3f}|';lines.append(line);print(line)
print('pass',passed)
with P('effects1022.csv').open('w',newline='')as f:
 w=csv.writer(f);w.writerow('split cut size parity random delta lo hi draw1 draw2 draw3 draw4'.split());w.writerows(rows)
P('table.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
