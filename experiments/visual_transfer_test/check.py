from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P174');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');lock=rd(r/'lock.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']==lock['audit']
assert lock['plan']==sha(r/'plan.md') and lock['input']==rd(r.parent/'P166/launch.json')['sha']
z=np.load(f);a=z['data'];assert a.shape==(25,2,2,4) and np.isfinite(a).all() and sum(z['n'])==14179
np.testing.assert_allclose(z['ap'],np.load(r.parent/'P173/agg.npz')['ap'],atol=1e-8)
assert np.all(a>=0) and np.all(a[:,:,:,1:]<=a[:,:,:,:1]) and np.all(a[:,:,:,0].sum(2)<=2*z['n'][:,None])
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
n,m,d,mag=(B@a.reshape(25,-1)).reshape(-1,2,2,4).transpose(3,0,1,2);assert n.min()>0
M=100*(m/n).mean(2);D=100*(d/n).mean(2);ans={}
for i,k in enumerate(('FP-NP','Psham-FP')):
 ans[k]=dict(M=stat(M[:,i]),D=stat(D[:,i]),gain=stat(D[:,i]-M[:,i]),counts=n[0,i].tolist(),up_down=stat(100*d[:,i,0]/n[:,i,0])+stat(100*d[:,i,1]/n[:,i,1]),changes=(mag[0,i]/n[0,i]).tolist())
ans['passed']=[ans[k][t][1]>th for k in ('FP-NP','Psham-FP') for t,th in [('D',60),('gain',0)]];print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
