"""How much could any three query classes change the pooled development result?"""
import numpy as np
import itertools
from pathlib import Path
D=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=np.load(D/'role_normsign.npz');r=np.load(D/'native_support.npz');g=np.load(D/'role_survival.npz');y=r['g'][r['s']];n=np.bincount(y)
assert np.array_equal(n,g['n']) and len(y)==14179
masks=np.ones((2300,25));ix=np.array(list(itertools.combinations(range(25),3)));masks[np.arange(2300)[:,None],ix]=0
assert np.all(masks.sum(1)==22)
for name,a in zip(('z','linear'),f['a']):
 o,b,c,t=(a[:4]+a[4:])/2
 for tag,z in [('P',(b-o+t-c)/2),('N',(c-o+t-b)/2),('D',t-o)]:
  x=np.bincount(y,weights=z);pool=100*(masks@x)/(masks@n)
  print(name,tag,'positive negative zero',sum(x>0),sum(x<0),sum(x==0),'macro %.5f min22 %.5f max22 %.5f'%(100*np.mean(x/n),pool.min(),pool.max()))
for tag,x in [('MVP-z',g['sums'][1,:,0]-g['sums'][0,:,0]),('MVP-mid',g['sums'][1,:,0]-g['sums'][3,:,0])]:
 v=100*(masks@x)/(masks@n);print(tag,'macro %.5f min22 %.5f max22 %.5f'%(100*np.mean(x/n),v.min(),v.max()))
