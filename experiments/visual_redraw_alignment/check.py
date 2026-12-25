from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P181');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,2,2,7) and np.isfinite(a).all() and z['max_error'].max()<2e-5
p=np.load(r.parent/'P180/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
old=p['data'][:,:,2,:,1,:];np.testing.assert_allclose(a[...,0],old[...,1],atol=1.e-8);np.testing.assert_allclose(a[...,1],old[...,3],atol=3e-5);np.testing.assert_allclose(a[...,2:].sum(-1),a[...,1],atol=4e-5)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={}
for i,k in enumerate(('all','deep')):
 n,u,radius,m,s,b,c=(B@a[:,:,i].mean(1)).T
 assert min(u)>0
 ans[k]={v:stat(100*x/u)for v,x in dict(R=radius,M=m,S=s,B=b,C=c,C_S=c-s,C_B=c-b,MS=m+s).items()};ans[k]['U']=stat(u/n)
x=ans['deep'];ans['passed']=[x['C_S'][1]>0,x['C'][1]>50,x['C_B'][1]>0,x['MS'][1]>50,ans['all']['C_S'][1]>0]
ans['errors']=z['max_error'].tolist();print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
