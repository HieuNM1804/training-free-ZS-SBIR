from pathlib import Path
import numpy as np,json,hashlib
p=Path(__file__).parent;f=p/'audit.jsonl';s=json.loads((p/'summary.json').read_text());assert hashlib.sha256(f.read_bytes()).hexdigest()==s[2]
a=np.array([json.loads(z)[1] for z in f.read_text().splitlines()]).reshape(25,100,10,100).transpose(0,2,1,3)
i,j=np.triu_indices(100,1);q=np.arange(100);out=[]
other=np.stack([q[(q!=l)&(q!=r)] for l,r in zip(i,j)])
for b in a:
 x=b[:,i,i]-b[:,i,j];y=b[:,j,j]-b[:,j,i];c=.5*(x+y);d=.5*(x-y)
 ok=(c>0)&(abs(d)>c);co=(x>0)&(y>0)
 e=(b.sum(1)[:,i]-b.sum(1)[:,j]-2*d)/98
 def part(k):
  o=other[:,k::2];return (b[:,o,i[:,None]]-b[:,o,j[:,None]]).mean(2)
 l,r=part(0),part(1);np.testing.assert_allclose((l+r)/2,e,atol=1.e-13)
 out.append(np.stack([c>0,co,ok,ok&(e*d>0),ok&(l*r>0),ok*d*d,ok*(d-e)**2,ok*(e*c>0),x*y<0],2).sum(1).tolist())
print(json.dumps(out))
