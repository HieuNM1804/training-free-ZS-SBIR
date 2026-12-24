from check import *
from itertools import combinations
for n0 in range(1,10):
 for b0 in range(1,n0+1):
  for c0 in range(n0+1):
   brute=np.mean([sum(a<b0 for a in z) for z in combinations(range(n0),c0)]);np.testing.assert_allclose(brute,b0*c0/n0)
res={}
for k,name in enumerate(['Qfix','Pfix','FP']):
 r={};v=[]
 for j,link in enumerate(['same','other']):
  a,b,c,e,n=t[:,j,k].T;u=np.stack([1-b/a,(b-c)/a,c/a,c/b,e/b,(c-e)/b],1);v.append(u);np.testing.assert_allclose(u[:,:3].sum(1),1,atol=1e-13);r[link]=[ci(z) for z in u.T]
 r['difference']=[ci(z) for z in (v[0]-v[1]).T];res[name]=r;print('partition',name,np.round(np.array(r['other'])[:3,:3]*100,3));print('diff',np.round(np.array(r['difference'])[3:,:3]*100,3))
f=D/'partition.json';buf=json.dumps(res,indent=1).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)
