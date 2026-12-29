from audit import *
from pathlib import Path
V=np.empty((320,2,42));old=[np.load(A/f'p664{k}.npz') for k in range(2)];a=old[0];y=a['cls'];keys=a['keys'];fold=a['spl'][:,0];second=(fold==1)&~np.isin(keys,keys[fold==0]);assert second.sum()==151
for k,h in enumerate(['86b01884374accf714dff543298ea1c86f97fbef747ffd63b88de40323b1827b','d3475994f8c195cdf7d6dbce3bdd2ce74ae6dd9aef222ae5133aa3ad95e785fc']):
 p=A/f'p665sum{k}.npz';assert sha(p)==h;z=np.load(p);ids=z['ix'];assert np.array_equal(ids,np.arange(k,320,2)) and np.array_equal(z['keys'],keys[ids]);V[ids]=z['v']
 if k:assert np.array_equal(n,z['names']) and np.array_equal(hs,z['hashes'])
 else:n=z['names'];hs=z['hashes']
H=np.stack([o['v'][:,:,0] for o in old]);d=100*((H[1,1]-H[1,0])-(H[0,1]-H[0,0]));err=abs(V.sum(2)-d[:,None]);assert err.max()<0.002 and np.max(abs(np.diff(V.sum(2),axis=1)))<1e-8
print('AP replay pp',err.max(),'classes',a['names']);rows=[['query','path','sample','n','chosen','effect','total','rest','top_here','chosen_rank']];parts=[['query','path','sample','negative','effect']]
for i,label in enumerate(a['names']):
 for j,path in enumerate(['gallery','readout']):
  first=(fold==0)&(y==i);main=abs(V[first,j].mean(0)).argmax()
  for stage,mask in [('first',first),('second_only',second&(y==i))]:
   v=V[mask,j].mean(0);order=np.argsort(-abs(v));r=[label,path,stage,mask.sum(),n[main],v[main],v.sum(),v.sum()-v[main],n[order[0]],1+np.where(order==main)[0][0]];rows.append(r);print(*r[:5],np.round(r[5:8],3),*r[8:]);parts.extend([[label,path,stage,n[b],v[b]]for b in order])
table(A/'results665.csv',rows);table(A/'parts665.csv',parts)
