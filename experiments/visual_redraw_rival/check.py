from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P179');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,2,4,2,12) and np.isfinite(a).all() and z['n'].sum()==14179
p=np.load(r.parent/'P167/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
np.testing.assert_allclose(a[...,0],p['data'][...,0],atol=1e-9);np.testing.assert_allclose(a[...,1],p['data'][...,9],atol=1e-9)
np.testing.assert_allclose(a[...,2],a[...,3:6].sum(-1),atol=1e-10);assert z['max_error']<2e-6
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={};
for i,band in enumerate(['all','deep']):
 ans[band]={}
 for j,key in enumerate(('CLIP','NP','FP','Psham')):
  a0,n,m,x,y,l,b,c,d,t,v,k=(B@a[:,:,j,i].mean(1)).T
  vals=(n/a0,x/m,y/m,l/m,b/n,c/n,d/n,t/n,v/n,k/n,(x-y)/m,m/n)
  ans[band][key]={s:stat(100*val)for s,val in zip(('swap','U','V','L','bothU','bothV','UgtV','positiveU','positiveV','positiveL','diff','margin_x100'),vals)}
q=ans['deep']['FP'];ans['passed']=[q['diff'][1]>0,q['U'][1]>50,q['bothU'][1]>75,ans['deep']['Psham']['diff'][1]>0]
print(q,ans['passed']);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
