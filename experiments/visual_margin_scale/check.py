from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P173');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,4,8) and np.isfinite(a).all() and sum(z['n'])==2499
p=np.load(r.parent/'P169/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
assert rd(r/'lock.json')['audit']==s['audit'] and rd(r/'lock.json')['plan']==sha(r/'plan.md')
assert rd(r/'lock.json')['input']==rd(r.parent/'P166/launch.json')['sha']
np.testing.assert_allclose(a[:,:,0],p['data'][:,:,1],atol=1e-10)
np.testing.assert_allclose(a[:,:,0],a[:,:,1]+a[:,:,2],atol=1e-10)
np.testing.assert_allclose(a[:,:,4],p['data'][:,:,5],atol=1e-10)
np.testing.assert_allclose(a[:,:,7],p['data'][:,:,6],atol=1e-10)
assert (a[:,:,7]>0).all() and (a[:,:,0]>0).all()
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={};u,dc,sc,vd,m,t,d,n=(B@a.reshape(25,-1)/25).reshape(-1,4,8).transpose(2,1,0)
for j,key in enumerate(('CLIP','NP','FP','Psham')):
 ans[key]={k:stat(100*v[j]) for k,v in zip(('D_share','S_share','M','S','D','D-M','D-S'),(dc/u,sc/u,m/n,t/n,d/n,(d-m)/n,(d-t)/n))}
ans['passed']=[ans['FP'][k][1]>v for k,v in zip(('D_share','D','D-M','D-S'),(50,75,0,0))];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
