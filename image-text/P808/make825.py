from pathlib import Path
import numpy as np
names=[]
for k in range(2):
 a=np.load(f'../P376/{k}.npz');b=np.load(f'p813{k}.npz');y=a['y'];ids=b['ids'].ravel();assert np.array_equal(y[ids],b['y'].repeat(2));ns=[int(np.unique(a['w'][y==i]).item()) for i in range(int(y.max())+1)];names.append(ns);rank=a['ranks'][ids,2];x=(b['checks'][:,32:64]==a['w'][ids,None]).any(1);print(x.sum(),((rank>0)&(rank<=32)).sum());assert np.array_equal(x,(rank>0)&(rank<=32))
s=Path('p824.py').read_text().replace('p824.npz','p825.npz');s=s[:s.index('  rng=np')]+f'  names={names!r}[k]\n'+'''  for i,(c,qs,vs) in enumerate(bucket):
   for k0 in (0,1):
    q,r=qs[k0],qs[1-k0];J=r.topk(32).indices;O=q.topk(32).indices;J=J[~t.isin(J,O)];nw=names[c];M=J==nw;u=q.clone();u[J]=r[J];only=q.clone();only[J[M]]=r[J[M]];rest=q.clone();rest[J[~M]]=r[J[~M]]
    rows=[vs[k0]]+[(G@x).cpu()for x in (u,only,rest)];val=metrics.evaluate_batch([(row,c)for row in rows],labels,200 if k else 0,200);records.append([*val[:,0].tolist(),nw,int(M.sum()),int((O==nw).sum()),int((r.topk(32).indices==nw).sum())]);check.append(float((vs[k0]-(G@q).cpu()).abs().max()))
   if i%100==99:print(i+1,flush=True)
'''+s[s.index(' np.savez_compressed'):];compile(s,'p825.py','exec');Path('p825.py').write_text(s)
