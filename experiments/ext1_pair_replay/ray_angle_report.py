from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'ray_angle-plan.md')=='03b1ed47229ace9ac65eef547f4edfa32b7ec802f1bea3ce983985d4e71aec9a'
a=np.load(d/'ray_angle.npz');b=np.load(d/'single_ray.npz');x=a['x'];z=b['x']*100;y=np.load(d/'word_collision.npz')['y'];I=np.arange(len(y))
assert a['cache']==b['cache'] and a['code']==sha(p.with_name('ray_angle.py')) and x.shape==(14179,98) and np.isfinite(x).all() and abs(x).max()<1.00001
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v,h=y>=0):
 n=np.bincount(y[h],minlength=25);t=np.bincount(y[h],v[h],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(key,n.sum(),'%.6f [%.6f %.6f] %d/%d'%(v[h].mean(),*ci,(t>0).sum(),(n>0).sum()))
for k in [0,49]:
 print(a['gpu'],'prefix' if k==0 else 'patch');c=x[:,k:k+49];ap=z[:,98+k:147+k];j=ap.argmax(1);r=c.argmax(1);d0=abs(c-c[I,j,None]);d0[I,j]=np.inf;t=d0.argmin(1);h=d0[I,t]<=.001
 show('near AP',ap[I,r]);show('near-F',ap[I,r]-z[:,196]);show('oracle-near',ap[I,j]-ap[I,r]);show('matched',ap[I,j]-ap[I,t],h);show('cos diff',d0[I,t],h)
 q=np.argsort(-c,kind='stable')[:,:48];l=q[:,::2];g=q[:,1::2];m=c[I[:,None],l]-c[I[:,None],g]<=.001;v=ap[I[:,None],l]-ap[I[:,None],g];n=m.sum(1)
 print('pairs',m.sum());show('near-far', (m*v).sum(1)/np.maximum(n,1),n>0);show('abs gap',(m*abs(v)).sum(1)/np.maximum(n,1),n>0)
