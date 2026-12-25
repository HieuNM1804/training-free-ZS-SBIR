from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P184');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];n=z['n'];p=np.load(r.parent/'P180/agg.npz')
assert a.shape==(25,2,2,2,13) and np.isfinite(a).all() and z['max_error']<2e-6
np.testing.assert_array_equal(n,p['n']);np.testing.assert_allclose(a.sum(2)[...,0],p['data'][:,:,3,:,1,0],atol=1e-8)
np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={}
for i,k in enumerate(('all','deep')):
 out={};c=[];Y=a[:,:,:,i].mean(1)
 for key,t in zip(['low','rest','pooled'],[Y[:,1],Y[:,0],Y.sum(1)]):
  w,m,u,g,o,l,np0,fp,ps,tie,tri,sg,so=(B@t).T
  assert u.min()>0 and np.all(m<=tri) and np.all(tri<=w)
  rates=dict(weight=w/(B@n),joint=m/w,eligible=u/m,sibling=g/u,other=o/u,diff=(o-g)/u,original=l/w,native=np0/w,fp=fp/w,strict=ps/w,tie=tie/w,three=tri/w,all_sibling=sg/w,all_other=so/w)
  out[key]={k0:stat(100*v)for k0,v in rates.items()};c.append(m/w)
 out['contrast']=stat(100*(c[0]-c[1]));ans[k]=out
x=ans['deep'];lo=x['low'];ans['passed']=[lo['joint'][1]>50,x['contrast'][1]>0,lo['sibling'][1]>50,lo['diff'][1]>0];print(ans['passed'],x)
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
