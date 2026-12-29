from pathlib import Path
import csv,numpy as np,hashlib
rows=[['split','contrast','n','mAP_XY','mAP_after','delta','lo','hi','positive_classes']]
for k in [0,1]:
 f=np.load(f'p797{k}.npz');p=np.load(f'../P784/p789{k}.npz');assert f['code']==hashlib.sha256(Path('p797.py').read_bytes()).hexdigest();assert all(np.array_equal(f[x],p[x])for x in ['ids','src','y','proof']);n=len(np.unique(f['y']));assert np.array_equal(f['y'],np.arange(n).repeat(20)) and len(np.unique(f['src']))==20*n and len(np.unique(f['ids']))==40*n
 base=f['ap'][:,2].astype(float)*100;d=(f['ap'][:,3].astype(float)*100-base).reshape(n,20,2);flag=(d>0).astype(float);other=(flag.sum((1,2))[:,None,None]-flag.sum(2,keepdims=True))/38
 excluded=(d.sum((1,2))[:,None,None]-d.sum(2,keepdims=True))/38
 sibling=flag[:,:,::-1];idx=np.random.default_rng(42).integers(n,size=(10000,n))
 for name,w in [('all',1.),('oracle',flag),('sibling',sibling),('matched',other),('sibling_minus_matched',sibling-other),('class_leave_pair_out',excluded>0)]:
  g=(w*d).mean((1,2));r=[k+1,name,base.size,base.mean(),base.mean()+g.mean() if name!='sibling_minus_matched' else '',g.mean(),*np.percentile(g[idx].mean(1),[2.5,97.5]),int((g>0).sum())];rows.append(r);print(k+1,name,np.round(r[5:8],4),'positive classes',r[-1],n)
 assert np.allclose(other[:,0,0],flag[:,1:].mean((1,2)))
with open('results798.csv','w',newline='')as f:csv.writer(f).writerows(rows)
