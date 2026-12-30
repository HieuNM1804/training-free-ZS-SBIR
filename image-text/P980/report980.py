from pathlib import Path as P
import hashlib,csv,numpy as np,json
sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
rows=[['split','model','method','test','pct','lo','hi']]
for k in range(2):
 p=P('../P977');f=p/f'p977{k}.npz';g=P(f'../P945/p946{k}.npz');a=np.load(f);b=np.load(g);assert all(sha(i)==json.loads((i.parent/'sha256.json').read_text())[i.name]for i in (f,g));assert all(np.array_equal(a[t],b[t])for t in ['y','idx']);y=a['y'];src=b['sources'];C=len(set(y));sel=np.random.default_rng(42).integers(C,size=(10000,C));valid=(y[:,None]==y)&(src[:,None]!=src);assert valid.any(1).all() and src.min()>=0;w=valid/valid.sum(1,keepdims=True);wrong=y[:,None]!=np.arange(C);stats=[]
 z=np.load(f'p980b{k}.npz');v=np.load(f'../P961/p961{k}.npz');assert z['code']==sha('p980b.py') and z['ref']==sha(f'../P977/p977{k}.npz') and z['origin']==sha(f'../P961/p961{k}.npz') and max(z['err'])<2e-5 and np.array_equal(z['full'],v['ap'][:,1:3]);assert all(np.array_equal(z[i],a[i])for i in ['idx','y']);print('checks',k,z['elapsed'],z['peak'],max(z['err']))
 for j,name in enumerate(['native','N49_F49']):
  L=z['loss'][:,:,j];total=L.sum(2).mean(0);B=lambda d:np.bincount(y,d,minlength=C);n=B(total);out=[]
  for key,v in [('semantic',a['mass'][:,:,1]),('observed',L[::-1]),('single',a['top'][:,:,1])]:
   r=np.where(wrong,v,-np.inf);q=r==r.max(2,keepdims=True);q=q/q.sum(2,keepdims=True);donor=w@q;assert np.allclose(donor.sum(2),1) and (donor[:,~wrong]==0).all();own=(q*L).sum(2).mean(0);other=(donor*L).sum(2).mean(0);out.append([own,other]);
   for test,t in [('self',own),('same_class',other),('difference',own-other)]:
    m=100*B(t);row=[k+1,name,key,test,m.sum()/n.sum(),*np.percentile(m[sel].sum(1)/n[sel].sum(1),[2.5,97.5])];rows.append(row);print(*row[:4],np.round(row[4:],3))
  stats.append(out)
 np.savez_compressed(f'audit980{k}.npz',idx=a['idx'],y=y,stats=stats,n=valid.sum(1))
with open('effects980.csv','w',newline='')as f:csv.writer(f).writerows(rows)
