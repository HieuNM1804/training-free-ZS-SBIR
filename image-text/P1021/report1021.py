from pathlib import Path as P
import hashlib,json,csv,numpy as np
sha=lambda f:hashlib.sha256(P(f).read_bytes()).hexdigest()
rows=[];body=[]
for k,C in enumerate([25,21]):
 a=np.load(f'../P1018/p1018b{k}.npz');X=a['out'][:,:,:,0].astype(float)*100;y=a['y'];n=np.bincount(y);assert len(n)==C and all(n==40) and str(a['code'])==sha('../P1018/p1018b.py');assert np.array_equal(a['out'],np.load(f'../P1020/p1020{k}.npz')['out'])
 sel=np.random.default_rng(42).integers(C,size=(10000,C));A=X[:,:,2:4];B=X[:,:,4:];d=A-B;v=d.mean(2)
 for key,z in [('avg',v),('size25',d[:,:,0]),('size24',d[:,:,1]),('vsP376',A.mean(2)-X[:,:,0]),('vsDD',A.mean(2)-X[:,:,1])]:
  line=[str(k+1),key]
  for col,t in [('all',z[:,0]),('200',z[:,1]),('200-all',z[:,1]-z[:,0])]:
   u=np.bincount(y,t);lo,hi=np.percentile(u[sel].sum(1)/n[sel].sum(1),[2.5,97.5]);rows.append([k+1,key,col,t.mean(),lo,hi]);line.append(f'{t.mean():+.3f} [{lo:.3f}, {hi:.3f}]')
  body.append('| '+' | '.join(line)+' |');print(body[-1])
with P('effects1021.csv').open('w',newline='')as h:
 w=csv.writer(h);w.writerow(['split','measure','cut','value','lo','hi']);w.writerows(rows)
P('table.md').write_text('\n'.join(body)+'\n')
