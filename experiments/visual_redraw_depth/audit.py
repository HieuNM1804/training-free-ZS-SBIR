"""Only reaggregate matched P144 outputs, never call an encoder or scorer."""
from pathlib import Path
import numpy as np,re,json,hashlib
r=Path('ket-qua/anh-anh');p=r/'P144';dst=r/'P188';read=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
val=read(p/'validation.json');N=14179
unit=np.empty((N,20));X=np.empty((N,20,5));ids=np.empty(N,object);y=np.empty(N,int);seen=np.zeros(N,int)
for dev,s in enumerate(val['shards']):
 assert s['exit']==0 and len(s['segments'])==71
 for f,h in zip(sorted((p/'segments'/str(dev)).glob('*.npz')),s['segments'],strict=True):
  m=read(f.with_suffix('.json'));assert m['sha']==sha(f)==h
  i=slice(2*m['start']+dev,2*m['stop']+dev,2);seen[i]+=1
  with np.load(f) as z:
   unit[i]=z['path_data'][:,8,:,1]/z['path_data'][:,8,:,0];ids[i]=z['sketches'];y[i]=z['class_ids'];X[i,:,:4]=z['path_data'][:,8,:,2:6];X[i,:,4]=z['ap_all']
assert (seen==1).all() and np.isfinite(X).all() and len(set(ids))==N
_,src=np.unique([re.sub(r'-[0-9]+[.]png$','',k)for k in ids],return_inverse=True);assert max(src)==2499
# AP=other_credit + precision_at_source/R, exact KD positions on full gallery.
R=np.zeros(25,int)
for c in range(25):
 idx=y==c;delta=X[idx,:,4]-X[idx,:,3];z=unit[idx];valid=z>.5
 R[c]=round(np.median(z[valid]/delta[valid]));assert R[c]>1
assert R.sum()==17100 and np.max(abs(X[:,:,4]-X[:,:,3]-unit/R[y,None]))<2.e-6
A=np.zeros((25,2,2,20,5));n=np.zeros((25,2,2),int)
for k in range(2500):
 ix=np.where(src==k)[0];c=y[ix[0]];assert (y[ix]==c).all()
 for b,m0 in enumerate((4,0)):
  t=X[ix,m0,3];lo,hi=np.where(t[None]-t[:,None]>=.30*(1.-1/R[c]))
  if len(lo):A[c,b]+=np.stack([X[ix[u]].mean(0) for u in (lo,hi)]);n[c,b]+=[1,len(lo)]
print('Gallery',R,n.sum(0));ref=np.load(r/'P186/agg.npz');np.testing.assert_array_equal(n[:,0],ref['n'][:,0]);np.testing.assert_allclose(A[:,0,:][:,:,[0,10,1,4],4],ref['data'][:,0,:,: ,5],atol=1e-6)
np.savez_compressed(dst/'agg.npz',data=A,n=n)
info=dict(modes=m['modes'],gallery=R.tolist(),validation=sha(p/'validation.json'),segments=142,max_error=float(np.max(abs(X[:,:,4]-X[:,:,3]-unit/R[y,None]))))
(dst/'source.json').write_bytes((json.dumps(info,indent=2)+chr(10)).encode())
