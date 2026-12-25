from pathlib import Path
import hashlib,numpy as np,json
r=Path('ket-qua/anh-anh/P172');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
f=r/'agg.npz';s=rd(r/'source.json');assert [f.stat().st_size,sha(f)]==s['receipt'] and sha(Path(__file__).with_name('audit.py'))==s['audit']==rd(r/'lock-b.json')['audit']
assert rd(r/'lock-b.json')['input']==rd(r.parent/'P171/manifest-locked.json')['runtime']
z=np.load(f);a=z['data'];assert a.shape==(25,10,10) and np.isfinite(a).all();assert len(set(z['n']))==2500
np.testing.assert_allclose(a[:,:,1],a[:,:,2]-a[:,:,3],atol=1e-10)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])/25
stat=lambda x:np.round([x[0],*np.quantile(x[1:],[.025,.975])],8).tolist()
ans={}
for j,name in enumerate('CLIP FP Psham MeanAttn Both SharedLogit Sham Angle Sketch Photo'.split()):
 v=B@a[:,j];x=v-B@a[:,1];q=ans[name]=dict(raw=stat(v[:,0]*100),assignment=stat(x[:,0]*100),margin=stat(x[:,1]),source=stat(x[:,2]),other=stat(x[:,3]),both=stat(x[:,4]*100),one=stat(x[:,9]*100))
 if j!=1:
  assert min(v[:,5])>0;q.update(sourceOnFix=stat(v[:,6]/v[:,5]),otherOnFix=stat(v[:,7]/v[:,5]),H4=stat((v[:,7]-v[:,6])/v[:,5]))
k=ans['Both'];ans['passed']=[k['assignment'][1]>0,k['other'][2]<0,k['source'][2]<0,k['H4'][1]>0];print(k,ans['passed']);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode())
