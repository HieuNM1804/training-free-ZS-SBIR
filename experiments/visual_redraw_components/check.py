from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P193');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');l=rd(r/'lock.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']==l['audit'] and sha(r/'plan.md')==l['plan']
z=np.load(f);a=z['data'];n=z['n'];p=np.load(r.parent/'P184/agg.npz')
assert a.shape==(25,2,2,4,15) and np.isfinite(a).all() and z['max_error']<2e-6
np.testing.assert_array_equal(n,p['n']);np.testing.assert_allclose(a[:,:,:,3,0],p['data'].sum(2)[:,:,1,2:4],atol=1e-8)
np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
np.testing.assert_allclose(a[...,3],a[...,4:8].sum(-1),atol=1e-10)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={}
for j,name in enumerate(('CLIP','NP','FP','Psham')):
 out={}
 for h,part in enumerate(('shared','fixed')):
  w,m,o,g,x,y,c,d,t,u,b,v,f,k,pos=(B@a[:,:,h,j].mean(1)).T
  res=dict(delta=g/w,need=100*t/w,suff=100*u/w,both=100*b/w,suffB=100*v/w,suffAB=100*f/w,gap=(x-y)/w,absolute=x/w,wrong=y/w,pos=100*pos/w)
  if g.min()>0:res.update(A=100*x/g,B=100*y/g,C=100*c/g,D=100*d/g)
  out[part]={q:stat(b) for q,b in res.items()}
 ans[name]=out
T=ans['Psham'];F=T['fixed'];ans['hypotheses']=[F['A'][1]>50,F['gap'][1]>0,F['both'][1]>50,T['shared']['gap'][1]>0]
print(T,ans['hypotheses']);(r/'decision.json').write_bytes(json.dumps(ans,indent=2).encode())
