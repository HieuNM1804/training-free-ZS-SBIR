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
assert sha(d/'risk_extra-plan.md')=='bbf73bcf45574eb8a81c0fa9bf0864323c341eaee2b7e4134af45ff94f2329f4'
edge=np.load(d/'omission.npz')['x'][:,2]>0
left,right=np.triu_indices(49,1);out=[]
for t in (0,1):
 q,u=np.where(abs(ap[:,left,t]-ap[:,right,t])<=.1);i,j=left[u],right[u]
 s=lambda x,f:x[q,i,f]-x[q,j,f]
 z=np.sign(s(ap,t));r=-np.sign(s(new,t));res=[]
 for ok in (q>=0,edge[q,i]&edge[q,j],np.minimum(ap[q,i,t],ap[q,j,t])>=F[q,t]):
    n=np.bincount(q,ok,minlength=len(y));agg=lambda v:np.bincount(q,v*ok,minlength=len(y))/np.maximum(1,n)
    res.append(np.stack([n,agg(r*s(ap,1-t)),agg(z*s(ap,1-t)),agg(-r*s(new,1-t)),agg(r*s(fix,1-t)),agg((z*r<0).astype(float)),agg(r*s(ap,t))]))
 out.append(res)
out=np.asarray(out)
for k in range(3):
 a=out[:,k];valid=a[:,0,:].min(0)>0
 print(k,'pairs',a[:,0,valid].sum(1),'directions',np.round(a[:,1,valid].mean(1),6))
 _,gain,control,cost,fixing,disagree,base=a.mean(0)
 for tag,v in zip(['target','AP control','vs AP','new savings','fixed','disagree','source'],[gain,control,gain-control,cost,fixing,disagree,base]):show(tag,v,valid)