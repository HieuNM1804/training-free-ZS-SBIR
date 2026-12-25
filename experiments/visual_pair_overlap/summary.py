from pathlib import Path
import numpy as np,json,hashlib
p=Path(__file__).parent;f=p/'audit.jsonl';g=p/'group.npy';rows=[json.loads(v)for v in f.read_text().splitlines()];assert len(rows)==2500
a=np.array([v[1]for v in rows]).reshape(25,100,10,100).transpose(0,2,1,3);group=np.load(g);i,j=np.triu_indices(100,1);out=[]
for n,b in enumerate(a):
 t=group[:,:,100*n:100*(n+1)];np.testing.assert_allclose(t[n],b.sum(1),atol=1.e-11)
 x=b[:,i,i]-b[:,i,j];y=b[:,j,j]-b[:,j,i];c=.5*(x+y);d=.5*(x-y);ok=(c>0)&(abs(d)>c)
 e=(b.sum(1)[:,i]-b.sum(1)[:,j]-2*d)/98
 F=(t.sum(0)-t[n])/2400;h=F[:,i]-F[:,j]
 groups=[(c>0).sum(1),c.sum(1)]
 for u in (np.broadcast_to(ok[0]&ok[2],ok.shape),np.ones_like(ok)):
  groups.extend([m.sum(1)for m in [u,u&(h*d>0),u&(e*d>0),u*d*d,u*(d-e)**2,u*(d-h)**2,u*h*d,u*h*h]])
 out.append(np.stack(groups,1).tolist())
print(json.dumps([out,[hashlib.sha256(v.read_bytes()).hexdigest()for v in [f,g]]]))
