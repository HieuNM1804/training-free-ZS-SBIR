from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P189');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);a=z['data'];n=z['n'];p=np.load(r.parent/'P188/agg.npz');assert a.shape==(25,2,2,12) and z['max_error'].max()<2e-5
np.testing.assert_array_equal(n,p['n']);v=p['data'];old=(v[:,:,1]-v[:,:,0])[:,:,[11,12,15,1],2].reshape(25,2,2,2)
err=np.max(abs(a[:,:,:,:2]-old)/np.maximum(1,n[:,:,0,None,None]));assert err<2e-6,err
np.testing.assert_allclose(a[...,1]-a[...,0],a[...,2:5].sum(-1),atol=1e-9)
np.testing.assert_allclose(a[...,4],a[...,5:7].sum(-1),atol=1e-9)
np.testing.assert_allclose(a[...,5],.5*(a[...,7]+a[...,9]),atol=1e-9)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(v):return np.round([v[0],*np.quantile(v[1:],[.025,.975])],7).tolist()
ans={};flags=[]
for i,key in enumerate(('Psham','CLIP')):
 den=B@n[:,i,0];assert den.min()>0
 d={};arr=a[:,i]
 for k,X in [('10',arr[:,0]),('11',arr[:,1]),('total',arr.sum(1))]:
  w=(B@X)/den[:,None];u=w.T
  row={l:stat(t)for l,t in zip(('old','new','normQ','normP','angle','q','p','q_before','p_before','q_after','p_after','joint'),u)}
  row.update(angle_norm=stat(u[4]-u[2]-u[3]),qp=stat(u[5]-u[6]),change=stat(u[1]-u[0]));d[k]=row
 ans[key]=d;x=d['total'];flags.append([x['angle'][1]>0,x['angle_norm'][1]>0,x['qp'][1]>0,all(d[k]['q_before'][1]>0 for k in ('10','11'))]);print(key,x)
ans.update(passed=flags[0]+[all(flags[1])],sensitivity=flags[1],errors=[err,*z['max_error']]);print(flags,ans['errors']);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
