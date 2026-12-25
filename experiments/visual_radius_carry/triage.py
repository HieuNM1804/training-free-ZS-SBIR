"""Exact full Ext-1 check, alternate hard set of P113b. Post-evaluation only."""
from pull import *
from report import Bootstrap
p=D.parent/'P113b';val=read(p/'validation.json');data=[];y=[];ties=[]
for g in (0,1):
 hs=val['shards'][g]['segments'];files=sorted((p/f'segments/{g}').glob('*.npz'));assert len(hs)==len(files)==71
 for f,sig in zip(files,hs):
  assert sha(f.read_bytes())==sig
  u=np.load(f);x=u['path_data'].sum(1);y.extend(u['class_ids']);r=x[:,33:37,1::2].reshape(-1,16)
  np.testing.assert_allclose(r.sum(1),x[:,0,5],atol=1e-7);data.extend(r[:,8:]);ties.extend(x[:,[4,5,6],3].sum(1))
y=np.array(y);assert len(y)==14179;b=Bootstrap(y);v=np.array(data)*100;prob=lambda z:b.ci(b.total(z));e=v[:,[4,5]].sum(1);continues=v[:,7];other=v.sum(1)-e
out=dict(N=len(y),total=prob(v.sum(1)),B10_nonnegative_A11_negative=prob(e),tiebound=prob(np.asarray(ties)*100),rest=prob(other),persistent=prob(continues),diff=prob(other-e),ratio=b.ci(b.total(other),b.total(e)),patterns={str(i):prob(v[:,i]) for i in range(8)})
print({k:u for k,u in out.items() if k!='patterns'});(D/'triage.json').write_text(json.dumps(out,default=lambda x:x.tolist(),indent=2))
