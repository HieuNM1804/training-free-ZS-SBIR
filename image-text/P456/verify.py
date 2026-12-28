from audit import *
from collections import Counter
p=A.parent
for f,h in json.loads((A/'locked.json').read_text()).items():assert sha(A/f)==h
rows=list(csv.DictReader((A/'choice.csv').open()))
for k in (0,1):
 d=p/f'P350/residual350a/{k}';m,y,x=read(d);j=np.array(m['indices']);T=np.concatenate([np.load(d/f)['tokens'] for f,h in json.loads((d/'checksums.json').read_text())]);z=np.load(A/f'{k}.npz');b=np.load(p/f'P376/{k}.npz');v=np.load(p/f'P302/{k}.npz');ap=v['ap'].astype(float).mean(0)*100
 assert np.array_equal(y,b['y'][j]) and np.array_equal(y,v['y'][j]) and np.array_equal(j,z['idx']) and np.array_equal(x[:,1,0],np.load(p/f'P454/{k}.npz')['scores'][:,k,0].astype(float)*100)
 gain=[];out=[]
 for i,t in enumerate(T):
  c=Counter(t[1:].ravel());outside=set(c)-set(t[0]);h=ap[:,y[i]];best=max(c[w] for w in outside);out.append(np.mean([h[w] for w in outside if c[w]==best]))
  ranks={w:r for r in reversed(range(32)) for w in t[1:,r] if w in outside and w!=b['w'][j[i]]};g=[]
  for r in set(ranks.values()):
   group=[w for w in ranks if ranks[w]==r];a=[h[w] for w in group if c[w]>1];l=[h[w] for w in group if c[w]==1]
   if a and l:g.append(np.mean(a)-np.mean(l))
  gain.append(np.mean(g))
 assert np.allclose(gain,z['d'][:,0,1]-z['d'][:,0,3],atol=1e-8,rtol=0)
 for r in rows:
  if r['policy']=='recur' and int(r['ext'])==k+1:
   G={'all':np.ones(len(j),bool),'miss32':(z['group']>32).all(1),'deep':(z['group']>512).all(1)}[r['group']];assert abs(float(r['ap'])-np.mean(np.array(out)[G]))<1e-8
 print(k+1,len(y),'verified',np.mean(out))
