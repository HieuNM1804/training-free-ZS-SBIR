"""P224. Source ranks are linked in evaluation only. Do not load any images."""
import hashlib,json,re
from pathlib import Path
import numpy as np
D=Path('ket-qua/anh-anh');P=D/'P224'
rd=lambda f:json.loads(f.read_bytes())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
experiments={'P207':[('TextQOff','TextNative'),('NativeQOff','CLIP'),('Best202','SketchOn')],'P205':[('PL','BothL')],'P208':[('ProfileP','Best202')]}
W=np.random.default_rng(42).multinomial(25,[.04]*25,size=10000)

def load(t):
 d=D/t;v=rd(d/'validation.json');assert v['baseline_exact'] and v['N']==14179 and sha(d/'visual.tgz')==v['bundle']
 Q=[];Y=[];items=[];names=None
 for g in v['shards']:
  fs=sorted((d/'segments'/str(g['shard'])).glob('*.npz'))
  assert len(fs)==len(g['segments'])==71 and g['exit']==0
  for f,h in zip(fs,g['segments']):
   m=rd(f.with_suffix('.json'));assert sha(f)==m['sha']==h and m['gallery_sha']==v['gallery']
   if names is None:names=m['modes']
   assert names==m['modes']
   with np.load(f)as z:
    Q.extend(z['sketches']);Y.extend(z['class_ids']);a=z['path_data'];b=a[:,7]
    items.append(np.stack([b[:,:,0],b[:,:,1],b[:,:,2],b[:,:,3],b[:,:,5],z['ap_all'],a[:,5,:,0],b[:,:,4]],2))
 assert len(Q)==len(set(Q))==14179 and len(set(Y))==25
 y=np.array(Y);b=np.concatenate(items);assert np.isfinite(b).all()
 G,C,A,I,V,AP,M,L=b.transpose(2,0,1)
 assert ((G>=C)&(C>=1)&(G<=17100)&(G==G.round())&(C==C.round())).all()
 # I=source-others, M=positives-negatives, L=others-negatives. Hence M-L=I/R.
 R=np.rint([np.median((I/(M-L))[y==j])for j in range(25)]).astype(int)
 assert R.sum()==17100 and R.min()>1
 N=R[y,None];assert (C<=N).all() and (G-C<=17100-N).all()
 np.testing.assert_allclose(M-L,I/N,atol=1e-12,rtol=0)
 err=abs(V+C/(G*N)-AP).max();assert err<=4*np.finfo(np.float32).eps
 return Q,y,v['gallery'],R,names,b,float(err)

