from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P170');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];assert a.shape==(25,7)and np.isfinite(a).all() and z['max_error'].max()<2e-5
p=np.load(r.parent/'P169/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
np.testing.assert_allclose(a[:,0],p['data'][:,2,1],atol=1e-7);np.testing.assert_allclose(a[:,1]+a[:,2],a[:,0],atol=1e-7);np.testing.assert_allclose(a[:,3]*2+a[:,4],a[:,0],atol=1e-7)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
d,k,v,b,h,c,n=(B@a).T
ans={name:stat(100*u) for name,u in zip(['key','value','control','excess','avg','agree'],[k/d,v/d,b/d,(k-b)/d,h/d,c/n])}
ans['err']=z['max_error'].tolist();ans['passed']=[ans['value'][1]>50,ans['excess'][1]>5 or ans['excess'][2]<-5,ans['avg'][1]>50,ans['agree'][1]>70];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
