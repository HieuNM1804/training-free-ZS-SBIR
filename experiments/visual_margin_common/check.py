from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P169');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,4,7) and np.isfinite(a).all() and sum(z['n'])==2499
p=np.load(r.parent/'P168/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
exp=p['data'][:,:,:,0].sum(axis=2)/24
np.testing.assert_allclose(a[:,:,0],exp,atol=1e-9)
assert np.all((a[:,:,2:]>=0)&(a[:,:,2:]<=1)) and np.all(a[:,:,0]>=a[:,:,1]-1e-10)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={};q,u,m,h,n,x,e=(B@a.reshape(25,-1)/25).reshape(-1,4,7).transpose(2,1,0)
for j,key in enumerate(('CLIP','NP','FP','Psham')):
 ans[key]={k:stat(100*v[j]) for k,v in zip(('U/Q','same','broad','cross','valid','validCross'),(u/q,m/n,h/n,x/e,n,e))}
ans['passed']=[ans['FP'][k][1]>v for k,v in zip(('U/Q','cross','broad'),(50,75,50))];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
