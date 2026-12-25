"""Only reaggregate matched P144 outputs, never call an encoder or scorer."""
from pathlib import Path
import numpy as np,re,json,hashlib
r=Path('ket-qua/anh-anh');p=r/'P144';dst=r/'P190';read=lambda f:json.loads(f.read_bytes());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
val=read(p/'validation.json');N=14179
unit=np.empty((N,20));X=np.empty((N,20,5));ids=np.empty(N,object);y=np.empty(N,int);seen=np.zeros(N,int)
V=np.zeros((N,2,12));
for dev,s in enumerate(val['shards']):
 assert s['exit']==0 and len(s['segments'])==71
 for f,h in zip(sorted((p/'segments'/str(dev)).glob('*.npz')),s['segments'],strict=True):
  m=read(f.with_suffix('.json'));assert m['sha']==sha(f)==h
  i=slice(2*m['start']+dev,2*m['stop']+dev,2);seen[i]+=1
  with np.load(f) as z:
   unit[i]=z['path_data'][:,8,:,1]/z['path_data'][:,8,:,0];ids[i]=z['sketches'];y[i]=z['class_ids'];X[i,:,:4]=z['path_data'][:,8,:,2:6];X[i,:,4]=z['ap_all']
   ch=z['pair_changes'].astype(float);hits=z['hits200'].astype(float)
   for t,(before,after) in enumerate([(11,12),(15,1)]):
    a,b=([after,before] if not t else [before,after]);idx=m['pairs'].index([a,b]);pair=ch[:,idx]
    assert np.array_equal(pair[:,4]-pair[:,5],hits[:,a]-hits[:,b])
    def score(k):return (ch[:,m['pairs'].index([k,0]),0]-ch[:,m['pairs'].index([k,0]),1])
    np.testing.assert_array_equal(score(a)-score(b),pair[:,0]-pair[:,1])
    V[i,t,:4]=pair[:,[0,1,4,5] if not t else [1,0,5,4]]
    for col,key in enumerate(['ap_all','ap200','ap1_100','ap101_200','ap201_1000','ap1001_end','hits200'],4):
     temp=z[key].astype(float);V[i,t,col]=temp[:,after]-temp[:,before]
assert (seen==1).all() and np.isfinite(X).all() and len(set(ids))==N
_,src=np.unique([re.sub(r'-[0-9]+[.]png$','',k)for k in ids],return_inverse=True);assert max(src)==2499
# AP=other_credit + precision_at_source/R, exact KD positions on full gallery.
R=np.zeros(25,int)
for c in range(25):
 idx=y==c;delta=X[idx,:,4]-X[idx,:,3];z=unit[idx];valid=z>.5
 R[c]=round(np.median(z[valid]/delta[valid]));assert R[c]>1
assert R.sum()==17100 and np.max(abs(X[:,:,4]-X[:,:,3]-unit/R[y,None]))<2.e-6
V[:,:,11]=(V[:,:,0]-V[:,:,1])/(R[y]*(17100-R[y]))[:,None]
np.testing.assert_allclose(V[:,:,6:10].sum(2),V[:,:,4],atol=1e-6)
np.testing.assert_array_equal(V[:,:,2]-V[:,:,3],V[:,:,10])
A=np.zeros((25,2,2,2,12));n=np.zeros((25,2,2),int)
for k in range(2500):
 ix=np.where(src==k)[0];c=y[ix[0]]
 for b,m0 in enumerate((4,0)):
  t=X[ix,m0,3];lo,hi=np.where(t[None]-t[:,None]>=.30*(1.-1/R[c]))
  if len(lo):A[c,b]+=np.stack([V[ix[u]].mean(0) for u in (lo,hi)]);n[c,b]+=[1,len(lo)]
g=np.zeros((25,2,12));np.add.at(g,y,V)
np.savez_compressed(dst/'agg.npz',data=A,n=n,ap=g,cls=np.bincount(y));print(n.sum(0),g.sum(0))
