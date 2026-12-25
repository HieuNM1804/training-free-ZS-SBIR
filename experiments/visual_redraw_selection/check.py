from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P180');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);arr=z['data'];assert arr.shape==(25,2,4,2,3,12) and np.isfinite(arr).all() and z['n'].sum()==14179
p=np.load(r.parent/'P179/agg.npz');np.testing.assert_array_equal(p['n'],z['n']);np.testing.assert_allclose(z['ap'],p['ap'],atol=1e-8)
np.testing.assert_allclose(arr[...,0,:],p['data'],atol=1e-9);np.testing.assert_allclose(arr[...,1,1:],arr[...,0,1:]+arr[...,2,1:],atol=1e-9)
np.testing.assert_allclose(arr[...,2],arr[...,3:6].sum(-1),atol=1e-10);assert z['max_error']<2e-6
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],7).tolist()
ans={}
for i,band in enumerate(['all','deep']):
 ans[band]={}
 for j,key in enumerate(('CLIP','NP','FP','Psham')):
  out={};a=arr[:,:,j,i].mean(1);sh=[]
  for t,sel in enumerate(('fixed','unselected','other')):
   a0,n,m,x,y,l,b,c,d,u,v,k=(B@a[:,t]).T
   out[sel]={s:stat(100*val) for s,val in dict(mass=n/a0,M=m/n,U=x/n,V=y/n,L=l/n,bothU=b/n,bothV=c/n,vs=(x-y)/n,half=(x-.5*m)/n).items()}
   if t<2:
    assert np.all(m>0);sh.append(np.array([x/m,y/m,l/m,b/n]))
    out[sel].update({s:stat(100*val) for s,val in zip(('Us','Vs','Ls'),sh[-1][:3])})
  out['selection']={s:stat(100*v)for s,v in zip(('Us','Vs','Ls','bothU'),sh[0]-sh[1])};ans[band][key]=out
q=ans['deep']['FP']['unselected'];ans['passed']=[q['M'][1]>0,q['vs'][1]>0,q['half'][1]>0,ans['deep']['Psham']['unselected']['vs'][1]>0,q['bothU'][1]>75]
print(q,ans['passed']);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode())
