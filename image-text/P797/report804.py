from pathlib import Path
import csv,numpy as np,hashlib
out=[['split','normalization','component','cross','stable','delta','lo','hi','coverage','matches']]
for k in (0,1):
 f=np.load(f'p804b{k}.npz');p=np.load(f'p803{k}.npz');assert f['code']==hashlib.sha256(Path('p804b.py').read_bytes()).hexdigest();assert all(np.array_equal(f[j],p[j])for j in ['ap','p','y','src','ids','proof']);v=f['detail'];r=f['stats'];y=f['y'];n=len(np.unique(y));assert np.array_equal(y,np.arange(n).repeat(20));assert f['checks'].max()<1e-5 and abs(v[:,:,0]-r[:,3:]).max()<1e-5;assert np.all(abs(r[:,3]-r[:,4])<=.05*r[:,1]+1e-8)
 idx=np.random.default_rng(42).integers(n,size=(10000,n));coverage=r[:,1].sum()/r[:,2].sum();print('split',k+1,'stats',r.sum(0),'coverage',coverage,'errors',f['checks'].max());den=v[:,:,1].reshape(n,20,2).sum(1);d=den[idx].sum(1);assert d.min()>0
 for j,mode in enumerate(['secant','endpoint']):
  a=v[:,:,4:].reshape(-1,2,2,23)[:,:,j];assert abs(a.sum(-1)-v[:,:,1]).max()<1e-6
  for name,x in [('late',a[:,:,17:].sum(-1)),('mlp10',a[:,:,20]),('att11',a[:,:,21]),('mlp11',a[:,:,22])]:
   g=x.reshape(n,20,2).sum(1);val=100*g.sum(0)/den.sum(0);draw=100*g[idx].sum(1)/d;row=[k+1,mode,name,*val,val[0]-val[1],*np.percentile(draw[:,0]-draw[:,1],[2.5,97.5]),coverage,int(r[:,0].sum())];out.append(row);print(mode,name,np.round(row[3:8],3))
with open('results804.csv','w',newline='')as fp:csv.writer(fp).writerows(out)
