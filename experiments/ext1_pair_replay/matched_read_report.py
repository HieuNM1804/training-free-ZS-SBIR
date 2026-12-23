from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda t:hashlib.sha256(t.read_bytes()).hexdigest()
assert sha(d/'matched_read-plan.md')=='ff1e6c0c1c0cf309263ad35a8ab2165af3abc031ff2efeac9f69622fddc01d19'
a=np.load(d/'matched_read.npz');x=a['x'];b=np.load(d/'one_direction.npz');c=np.load(d/'word_collision.npz');r=np.load(d/'tied_exact.npz')
assert x.shape==(14179,30) and np.isfinite(x).all() and a['code']==sha(p.with_name('matched_read.py')) and a['err']<1e-7
for k in ('cache','evaluator'):assert a[k]==r[k]
y,gl=c['y'],c['gl'];i,h,g,j,jf,jm=x[:,:6].astype(int).T
for v,t in zip([i,h,x[:,20],x[:,21],x[:,22]],[c['src'],b['chosen'][:,0],r['base'],r['ap'],b['x'][:,0,6]]):np.testing.assert_array_equal(v,t)
assert (gl[h]==y).all() and all((gl[z]!=y).all() for z in (j,g,jf,jm))
f=x[:,6]>x[:,7];assert (j==np.where(f,jf,jm)).all()
assert not ((x[:,14]<-1e-5) & (x[:,10]>x[:,11]+1e-5)).any()
W=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);df=x[:,16]-x[:,17];dg=x[:,18]-x[:,19];D=np.maximum(abs(df),abs(dg))
for mask in (y>=0,D<=.001):
 n=np.bincount(y[mask],minlength=25);print(a['gpu'],mask.sum(),n)
 print('absF absG',abs(df[mask]).mean(),abs(dg[mask]).mean(),D[mask].max())
 print('F M U V forcedF forcedU forcedV',x[mask,20:27].mean(0)*100)
 for u,v in ((25,26),(25,24),(26,24),(22,23)):
    t=np.bincount(y[mask],(x[mask,u]-x[mask,v])*100,minlength=25);ci=np.quantile((W@t)/(W@n),[.025,.975]);print(u,v,'%.6f [%.6f %.6f] %d/25'%(t.sum()/n.sum(),*ci,(t>0).sum()))
print('jF/jM',sum(jf!=jm),'F fail',f.sum(),'M new',sum(~f&(x[:,8]>x[:,9])))
