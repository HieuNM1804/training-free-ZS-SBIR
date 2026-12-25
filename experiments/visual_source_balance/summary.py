from pathlib import Path
import json, hashlib,numpy as np
p=Path(__file__).parent
assert 'finished 2500' in (p/'log').read_text()
x=[json.loads(s) for s in (p/'audit.jsonl').read_text().splitlines()];assert len(x)==2500
ids,a,c=zip(*x);a=np.array(a).reshape(25,100,10,100).transpose(0,2,1,3);c=np.array(c).reshape(25,100,10).mean(1)
win=lambda d:(d>0)+.5*(d==0);ix,jx=np.triu_indices(100,1)
def tab(z):
 d=z.diagonal(axis1=-1,axis2=-2)[...,None]-z
 one=d[:,:,ix,jx];two=d[:,:,jx,ix];b=(one+two)*.5
 return [v.mean(-1)for v in [b,win(b),(win(one)+win(two))*.5,(one>0)&(two>0)]]
M=np.stack([*tab(a),c,*tab(np.roll(a,1,axis=-1))[:2]],-1);assert M.shape==(25,10,7)
for j in (0,1,2):
 u=a[j,1];z=u.diagonal().mean()-(u.sum()-u.trace())/9900;assert abs(z-M[j,1,0])<1.e-10
print(json.dumps([list(ids),M.tolist(),hashlib.sha256((p/'audit.jsonl').read_bytes()).hexdigest()]))
