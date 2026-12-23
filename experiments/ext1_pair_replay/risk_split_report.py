from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'risk_split-plan.md')=='2aa7e59ee71533bdb1b408abdea39ed53365967a1d9c303a7dedb8f53bda2fa2'
a=np.load(d/'risk_split.npz');X=a['x']*100;c=np.load(d/'word_collision.npz');y=c['y'];L=c['gl'];fold=a['fold'];N=np.zeros((25,601),int);np.add.at(N,(L,c['gt']),1);h=N[y,c['qt']]>0
assert a['code']==sha(p.with_name('risk_split.py')) and a['cache']==np.load(d/'single_ray.npz')['cache'] and X.shape==(14179,49,2,4)
assert np.isfinite(X).all() and X.min()>=0 and X.max()<=100
rng=np.random.default_rng(42)
for k in range(25):
 r=rng.permutation(np.delete(np.arange(25),k));m=np.isin(L,r[:12]);v=np.where(L==k)[0];m[rng.permutation(v)[:len(v)//2]]=True;np.testing.assert_array_equal(m,fold[k])
fix,new,ap,f=X.transpose(3,0,1,2);assert np.ptp(f,axis=1).max()<1e-9 and (fix+f<=100.000001).all() and (new+ap<=100.000001).all();F=f[:,0];print(a['gpu'],fold.sum(1).min(),fold.sum(1).max(),F.mean(0))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(label,v,m=y>=0):
 n=np.bincount(y[m],minlength=25);t=np.bincount(y[m],v[m],minlength=25);ci=np.quantile((w@t)/(w@n),[.025,.975]);print(label,n.sum(),'%.6f [%.6f %.6f] %d/25'%(t.sum()/n.sum(),*ci,(t>0).sum()))
T=[];show('F',F.mean(1))
for name,t in [('risk',-new),('fix',fix),('AP',ap)]:
 mask=t==t.max(1,keepdims=True);wt=mask/mask.sum(1,keepdims=True);same=(ap*wt).sum(1);cross=(ap*wt[:,:,::-1]).sum(1);v=(cross-F).mean(1);T.append(v)
 print(name,'ties',sum((mask.sum(1)>1).ravel()),'cross',cross.mean(0),'gains',(cross-F).mean(0));show('gain',v);show('same-cross',(same-cross).mean(1));show('present',v,h);show('absent',v,~h)
show('risk-fix',T[0]-T[1]);show('AP-risk',T[2]-T[0])
