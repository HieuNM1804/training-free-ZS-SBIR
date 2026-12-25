from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P187');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']
z=np.load(f);A=z['data'];n=z['n'];old=np.load(r.parent/'P186/agg.npz')
assert A.shape==(25,2,2,4,4,3) and np.isfinite(A).all() and z['max_error']<2e-6
np.testing.assert_array_equal(n,old['n']);np.testing.assert_array_equal(z['ap'],old['ap'])
for a,b in [(0,0),(1,2)]:np.testing.assert_allclose(A[:,:,:,:,0,a],old['data'][:,:,:,:,b],atol=1e-8)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
ans={};stable=True
for i,key in enumerate(('single','all_sources')):
 mass=B@n[:,i,0];assert mass.min()>0
 g={}
 for k,m in enumerate(('CLIP','NP','FP','Psham')):
  def metric(q,h):return (B@A[:,i,q,k,:,h])/mass[:,None]
  l,u=100*metric(0,0),100*metric(1,0);diff=u-l;var=metric(1,2)-metric(0,2)
  g[m]={s:dict(low=stat(l[:,a]),high=stat(u[:,a]),delta=stat(diff[:,a]),spread2=stat(var[:,a])) for a,s in enumerate(('raw','adj','even','odd'))}
  g[m]['vsRaw']=stat(diff[:,1]-diff[:,0]);g[m]['varianceDrop']=stat(var[:,0]-var[:,1]);
  if m=='Psham':
   for nm in ('adj','even','odd'):
    p=g[m][nm];stable=stable and p['low'][1]>50 and max(map(abs,p['delta'][1:]))<5
 ans[key]=g
x=ans['single']['Psham'];ans['passed']=[x['adj']['low'][1]>50,max(map(abs,x['adj']['delta'][1:]))<5,x['vsRaw'][1]>0,stable,x['varianceDrop'][1]>0]
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+chr(10)).encode());print(ans['passed'],x,ans['all_sources']['Psham'],ans['single']['CLIP'])
