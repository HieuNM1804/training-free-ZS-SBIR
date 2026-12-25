from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P186');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);A=z['data'];n=z['n'];assert A.shape==(25,2,2,4,8) and n.shape==(25,2,2) and np.isfinite(A).all() and z['max_error']<2e-6
assert (n[:,:,1]>=n[:,:,0]).all() and np.all(n[:,:,0]<=100)
np.testing.assert_allclose(z['ap'],np.load(r.parent/'P185/agg.npz')['ap'],atol=1e-9)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={}
for i,key in enumerate(('single','all_sources')):
 mass=B@n[:,i,0];assert mass.min()>0
 g={}
 for k,m in enumerate(('CLIP','NP','FP','Psham')):
  a=(B@A[:,i,0,k])/mass[:,None];b=(B@A[:,i,1,k])/mass[:,None]
  assert np.min(b[:,6+i]-a[:,6+i])>=.30-1e-10
  g[m]={name:dict(low=stat(100*a[:,j]),high=stat(100*b[:,j]),delta=stat(100*(b-a)[:,j]))for j,name in enumerate(['one','two','margin','spread','class_margin','ap','ex1','ex100'])}
 g['counts']=n[:,i].sum(0).tolist();ans[key]=g
x=ans['single']['Psham'];y=ans['all_sources']['Psham'];eq=lambda u:u['two']['delta'][1]>-5 and u['two']['delta'][2]<5
ans['passed']=[x['one']['low'][1]>50,x['two']['delta'][1]>0,eq(x),y['one']['low'][1]>50 and eq(y)]
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode());print(ans['passed'])
