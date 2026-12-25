from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P177');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
v=rd(r/'validation.json');assert sha(r/'plan.md')==v['plan'] and sha(r/'visual.tgz')==v['bundle']
a=[];ids=[];err=[]
for s in v['shards']:
 fs=sorted((r/'segments'/str(s['shard'])).glob('*.npz'));assert len(fs)==len(s['segments'])==71
 for f,h in zip(fs,s['segments']):
  assert sha(f)==h
  with np.load(f) as z:
   x=z['ap_all'].astype(float);y=z['path_data'];ids.append(z['class_ids']);a.append(y)
   for k,(d,q,t)in enumerate(((3,4,11),(7,8,12))):err.append(np.max(abs(y[:,k,0]-(x[:,2]+x[:,t]-x[:,d]-x[:,q]))))
y=np.concatenate(ids);v=np.vstack(a);assert v.shape==(14179,2,8) and np.isfinite(v).all() and max(err)<2e-6
np.testing.assert_allclose(v[:,:,1]+v[:,:,2],v[:,:,0],atol=1e-10)
np.testing.assert_allclose(v[:,:,3]+v[:,:,4],v[:,:,0],atol=1e-10)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def st(z):
 n=np.bincount(y,weights=z);t=(B@n)/(B@np.bincount(y));return [t[0],*np.quantile(t[1:],[.025,.975]),int((n>0).sum())]
ans={'max_error':float(max(err))}
for side,rows in [('Q',v[:,0]),('P',v[:,1]),('P-Q',v[:,1]-v[:,0])]:
 C,K,W,U,V,L,num,_=rows.T
 ans[side]={name:st(100*data) for name,data in {'C':C,'K':K,'W':W,'side_K':U,'side_W':V,'late_K':L,'early_K':K-L,'W-K':W-K,'V-U':V-U,'late-early':2*L-K}.items()}
 ans[side]['raw_pairs']=st(num)
 np.testing.assert_allclose(ans[side]['C'][:3],rd(r.parent/'P176/decision.json')[side]['C'][:3],atol=3e-5,rtol=0)
ans['passed']=[bool(ans['P-Q'][k][1]>0)for k in ('W-K','V-U','K','late-early')]
np.savez_compressed(r/'agg.npz',n=np.bincount(y),data=np.stack([v[y==i].sum(0)for i in range(25)]),max_error=np.array(max(err)))
(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode());print(ans['P-Q'],ans['passed'])
