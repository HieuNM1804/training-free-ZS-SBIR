from pathlib import Path
import numpy as np,json,hashlib
r=Path('ket-qua/anh-anh/P176');rd=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
v=rd(r/'validation.json');assert sha(r/'plan.md')==v['plan'] and sha(r/'visual.tgz')==v['bundle']
X=[];cls=[];delta=[]
for s in v['shards']:
 fs=sorted((r/'segments'/str(s['shard'])).glob('*.npz'));assert len(fs)==len(s['segments'])==71
 for f,h in zip(fs,s['segments']):
  assert sha(f)==h;meta=rd(f.with_suffix('.json'))
  with np.load(f)as z:
   cls.append(z['class_ids']);X.append(np.stack([z['ap_all'].astype(float)*100.,z['hits200']],2).astype(float))
   delta.append(np.stack([(z['pair_changes'][:,meta['pairs'].index(p),0].astype(float)-z['pair_changes'][:,meta['pairs'].index(p),1]) for p in ([6,9],[5,10])],1))
x=np.vstack(X);y=np.concatenate(cls);net=np.vstack(delta);assert x.shape==(14179,13,2)
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def st(z):
 n=np.bincount(y,weights=z);t=(B@n)/(B@np.bincount(y));return [t[0],*np.quantile(t[1:],[.025,.975]),int((n>0).sum())]
ans={};parts=[]
for k,di,sc,f,l,t in [('Q',3,4,6,9,11),('P',7,8,5,10,12)]:
 part=np.stack([x[:,f]-x[:,l],x[:,l]-x[:,t],x[:,t]-x[:,di]-x[:,sc]+x[:,2]],axis=1)
 np.testing.assert_allclose(part.sum(1),x[:,f]-x[:,di]-x[:,sc]+x[:,2]);parts.append(part)
q,g=parts
z=g-q
for name,t in [('Q',q),('P',g),('P-Q',z)]:
 ans[name]={s:st(m) for s,m in zip(('A','B','C','I','A-B-C','hits'),[t[:,0,0],t[:,1,0],t[:,2,0],t[:,:,0].sum(1),t[:,0,0]-t[:,1:,0].sum(1),t[:,0,1]])}
 np.testing.assert_allclose(ans[name]['I'][:3],rd(r.parent/'P175/interaction.json')[name][:3],atol=1e-8)
ans['P-Q']['pairs']=st(net[:,1]-net[:,0]);ans['passed']=[bool(ans['P-Q'][k][1]>0) for k in ('A','A-B-C','hits','pairs')]
print(ans);(r/'decision.json').write_bytes((json.dumps(ans,indent=2)+'\n').encode());np.savez_compressed(r/'agg.npz',data=np.stack([np.stack([np.bincount(y,weights=p[:,i,0]) for i in range(3)]) for p in parts]),n=np.bincount(y))
