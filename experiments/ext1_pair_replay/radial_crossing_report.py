from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'radial_crossing-plan.md')=='d063e7c9700c803aa9fe2af93ee67ebc72867a997d61bb49e88aeb652c851fd3'
r=np.load(d/'radial_crossing.npz');m=np.load(d/'radial_location.npz');y=r['y'];g=r['g'];x=r['x'];a=r['ap'];b=r['bins']
assert sha(p.with_name('radial_crossing.py'))==r['code']
for k in ['sketch','photo','y','evaluator','base']:np.testing.assert_array_equal(r[k],m[k])
np.testing.assert_allclose(a,m['end'],rtol=0,atol=4e-7)
n=np.bincount(y);cost=x[:,:,0]-x[:,:,1];delta=a[:,1]-a[:,0];z=b[:,:,0]-b[:,:,1]
np.testing.assert_allclose(z.sum(1),delta,atol=1e-10);np.testing.assert_allclose(cost.sum(1),np.bincount(y,delta),atol=1e-8)
assert not x[g,np.arange(len(g))].any();print(r['gpu'],r['code'],sha(d/'radial_crossing.npz'));print('AP',100*a.mean(0))
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000);den=boot@n
def show(tag,t):
    print(tag,'%.5f [%.5f,%.5f] %d/25'%(100*t.sum()/len(y),*np.quantile(100*(boot@t)/den,[.025,.975]),sum(t>0)))
show('delta',cost.sum(1));print('gross +/-',100*x[:,:,:2].sum((0,1))/len(y))
for k,v in enumerate(z.T):show('quarter '+str(k+1),np.bincount(y,v))
C=np.arange(25);f=x[:,:,2:].mean(2)/n[:,None]
for mode in ['all','even','odd']:
    w=np.zeros_like(cost)
    for i in C:
        for j in C[C!=i]:
            a0=C[(C!=i)&(C!=j)];t=a0 if mode=='all' else a0[int(mode=='odd')::2]
            h=f[t][:,g==j].mean(0);v=np.median(h);q=(h>v).astype(float)
            if np.any(h==v):q[h==v]=(len(h)/2-q.sum())/sum(h==v)
            assert abs(q.sum()-len(h)/2)<1e-8;w[i,g==j]=q
    hi=(w*cost).sum(1);lo=cost.sum(1)-hi
    for k,t in [('high',hi),('low',lo),('diff',hi-lo)]:show(mode+' '+k,t)
    print(mode,'gross high',100*(w[:,:,None]*x[:,:,:2]).sum((0,1))/len(y))

    # Exploratory control for the opportunity to move. Compare the share of
    # gross AP movement that benefits R at matched query and negative classes.
    h=np.stack([np.bincount(g,row,minlength=25) for row in w*x[:,:,0]])
    l=np.stack([np.bincount(g,row,minlength=25) for row in (1-w)*x[:,:,0]])
    p0=np.stack([np.bincount(g,row,minlength=25) for row in w*x[:,:,:2].sum(2)])
    p1=np.stack([np.bincount(g,row,minlength=25) for row in (1-w)*x[:,:,:2].sum(2)])
    def ratio(x,y):return np.divide(x,y,out=np.zeros_like(x),where=y>0)
    mass=ratio(p0*p1,p0+p1)
    for k,t,nm in [('unadjusted',h,p0),('unadjusted low',l,p1),('matched high',mass*ratio(h,p0),mass),('matched low',mass*ratio(l,p1),mass),('matched diff',mass*(ratio(h,p0)-ratio(l,p1)),mass)]:
        u=t.sum(1);v=nm.sum(1);ci=np.quantile(100*(boot@u)/(boot@v),[.025,.975]);print(mode,k,'%.5f [%.5f, %.5f] %d/25'%(100*u.sum()/v.sum(),*ci,(u>0).sum()))
    print('matched class pairs',np.sum(mass>0))

    # Exposure is the fraction of positives behind a negative in the original
    # ranking, including items unchanged in R. Estimate net reduction, not a
    # probability that the same positive photo was repaired.
    def per_pair(arr):return np.stack([np.bincount(g,row,minlength=25) for row in arr])
    e0=per_pair(w*x[:,:,2]);e1=per_pair((1-w)*x[:,:,2]);m0=per_pair(w*x[:,:,3]);m1=per_pair((1-w)*x[:,:,3])
    np.testing.assert_allclose((e0+e1).sum(1),x[:,:,2].sum(1))
    mm=ratio(e0*e1,e0+e1);hh=ratio(e0-m0,e0);ll=ratio(e1-m1,e1)
    print(mode,'matched baseline pairs',np.sum(mm>0),'exposure/high share',e0.sum()/(e0+e1).sum())
    for k,z0 in [('relative high',hh),('relative low',ll),('relative difference',hh-ll)]:
        u=(mm*z0).sum(1);v=mm.sum(1);ci=np.quantile(100*(boot@u)/(boot@v),[.025,.975]);print(mode,k,'%.5f [%.5f, %.5f] %d/25'%(100*u.sum()/v.sum(),*ci,(u>0).sum()))
    for k,u,v in [('unmatched high',e0-m0,e0),('unmatched low',e1-m1,e1)]:print(mode,k,round(100*u.sum()/v.sum(),6))
    print(mode,'net reduction in AUC error',100*(1-x[:,:,3].sum()/x[:,:,2].sum()))
