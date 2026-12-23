from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'retained_pairs-plan.md')=='c20f8fec4431971d6610b1f19598f502fb8f919a5d823f3a3e27d06ac5475ea4'
a=np.load(d/'retained_pairs.npz');b=np.load(d/'single_ray.npz');x=a['x']*100;z=b['x']*100;y=np.load(d/'word_collision.npz')['y'];N=np.bincount(y);I=np.arange(len(y))
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('retained_pairs.py')) and x.shape==(14179,4,4) and np.isfinite(x).all() and a['err']<1e-8
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v):
 t=np.bincount(y,v);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(key,'%.6f [%.6f %.6f] %d/25'%(v.mean(),*ci,(t>0).sum()))
print(a['gpu'],a['err'])
for k in [0,1]:
 print('patch' if k else 'prefix');vals=[]
 for t in [0,1]:
    j=49*k+z[:,49*k+98*t:49*k+98*t+49].argmax(1)
    fix,new,c0,c1=x[:,2*k+t].T;ap=z[I,j+98];delta=ap-z[:,197]
    assert max(abs(fix-z[I,j]).max(),abs(fix+new*0+c0+z[:,197]-100).max(),abs(delta-(fix-new+c0-c1)).max())<1e-7
    print('fix new sharedEffect delta AP',np.round([v.mean() for v in (fix,new,c0-c1,delta,ap)],6));vals.append(np.stack([fix,-new,c0-c1,delta]))
 diff=vals[1]-vals[0]
 for lab,v in zip(['fix','new reduction','shared','total','test'],[*diff,diff[1]-.5*diff[3]]):show(lab,v)
