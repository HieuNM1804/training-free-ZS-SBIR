"""Bootstrap fixed finite-sample extrema. These are not deployable AP results."""
from pathlib import Path
import numpy as np,json
r=Path('ket-qua/anh-anh/P183');s=json.loads((r/'source.json').read_bytes());z=np.load(r/'agg.npz');X=z['data'];n=z['n']
assert s['rows']==353 and s['segments']==2982 and X.shape==(25,2,6) and n.sum()==14179 and n.min()>0
assert np.all(X[:,:,3]+1e-8>=X[:,:,2])and np.all(X[:,:,2]+1e-8>=X[:,:,1])and np.all(X[:,0,3]+1e-8>=X[:,1,3])
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,[1/25]*25,10000)])
def stat(x):return np.round([x[0],*np.quantile(x[1:],[.025,.975])],6).tolist()
a={}
for i,k in enumerate(('all','subset')):
 f,c,s,q,h,t=((B@X[:,i])/(B@n)[:,None]).T
 assert abs(f[0]-70.352569)<1.e-5 and np.all(q>f)
 a[k]={v:stat(u)for v,u in dict(base=f,by_class=c,by_source=s,by_query=q,over_base=q-f,query_only=q-s,per_drawing=100*(q-s)/(q-f),left=100-q,loss_frac=100*(100-q)/(100-f),under50=100*t,low_loss=100*h/(100-q),low_mean=100-h/t).items()};a[k]['count']=int(X[:,i,-1].sum())
a['passed']=[a['all'][k][1]>th for k,th in [('by_query',72.353),('per_drawing',50),('loss_frac',50),('low_loss',50)]]
print(a);(r/'decision.json').write_text(json.dumps(a,indent=2)+chr(10),'utf8')
