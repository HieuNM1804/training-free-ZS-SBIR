"""Post hoc audit. Randomize source labels within each class in the evaluator only."""
from pathlib import Path
import hashlib, numpy as np,json
p=Path(__file__).parent;f=p/'audit.jsonl'
z=[json.loads(s)[1]for s in f.read_text().splitlines()];assert len(z)==2500
A=np.array(z).reshape(25,100,10,100).transpose(0,2,1,3);i,j=np.triu_indices(100,1)
rng=np.random.default_rng(42)
def test(a,perm):
 z=a[:,:,perm];d=z.diagonal(axis1=1,axis2=2)[:,:,None]-z
 e=(d[:,i,j]+d[:,j,i])*.5
 return np.stack([e.mean(1),((e>0)+.5*(e==0)).mean(1)],1)
idx=np.arange(100);out=[]
for a in A:
 exact=test(a,idx);ref=test(a,np.roll(idx,1));null=np.stack([test(a,rng.permutation(100))for j0 in range(128)])
 out.append(np.stack([exact,ref,null.mean(0)]))
print(json.dumps([np.array(out).tolist(),hashlib.sha256(f.read_bytes()).hexdigest()]))
