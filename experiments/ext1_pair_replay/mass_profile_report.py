"""Compare sorted mass profiles across source, same-class and other photos."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
f=np.load(d/'mass_profile.npz');m=np.load(d/'mass_swap.npz')
assert sha(d/'mass_profile-plan.md')=='2d1445ea419ed224c4166fc8ccdc4e7fe8a6fe32763a882cfd461409a0173bc0'
assert f['code']==sha(p.with_name('mass_profile.py'))
for k in ['sketch','photo']:assert f[k]==m[k]
y=m['y'];g=f['gl'];s=f['s'];np.testing.assert_array_equal(g[s],y)
print(f['gpu'],f['code'],sha(d/'mass_profile.npz'))
for k,n in [('q',14179),('p',17100)]:
    x=f[k].astype(float);w=x[:,:,:49];r=x[:,:,49];a=(w*w).sum(2)
    assert w.shape==(n,2,49) and (np.diff(w)>=0).all() and (r>=a-1e-7).all()
    np.testing.assert_allclose(w.sum(2),1,atol=1e-6)
    print(k,'G C median Neff',np.median(1/a,0),'mean self',a.mean(0),'cross',(r-a).mean(0),'peak',w[:,:,-1].mean(0))
    if k=='q':q=np.sqrt(w[:,1])
    else:h=np.sqrt(w)
b=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(name,v,mask=y>=0):
    t=np.bincount(y[mask],v[mask],minlength=25);n=np.bincount(y[mask],minlength=25);cnt=b@n;ok=cnt>0
    if ok.any():print(name,mask.sum(),round(v[mask].mean(),8),np.quantile((b@t)[ok]/cnt[ok],[.025,.975]),sum(t>0),sum(n>0))
ng=np.bincount(g)[y];z=np.stack([h[g==j].sum(0) for j in range(25)])[y];u=[]
for name,vec in [('source',h[s]),('same',(z-h[s])/(ng-1)[:,None,None]),('diff',(h.sum(0)-z)/(len(g)-ng)[:,None,None])]:
    D=1-(q[:,None]*vec).sum(2);v=D[:,0]-D[:,1];u.append(v);print(name,D.mean(0));stat('drop',v)
stat('source-same',u[0]-u[1]);stat('same-diff',u[1]-u[2]);G,C=m['ap'][1,:,:,0].astype(float);delta=100*(C-G)
for name,mask in [('same farther',u[1]<0),('same closer',u[1]>=0),('margin worse',u[1]<u[2]),('margin better',u[1]>=u[2])]:stat('AP '+name,delta,mask)

# Conditioning on photos with at least one sketch in Ext-1
has=np.bincount(s,minlength=len(g))>0
assert np.all(np.bincount(g[has])==100)
others=(np.stack([h[has&(g==j)].sum(0) for j in range(25)])[y]-h[s])/99
rest=(z-h[s]-others*99)/(ng-100)[:,None,None]
for name,v in [('sources only',others),('remaining',rest)]:
    D=1-(q[:,None]*v).sum(2);a=D[:,0]-D[:,1];print(name,D.mean(0));stat('source minus reference improvement',u[0]-a)
    stat('AP farther',delta,a<0)
    stat('AP closer',delta,a>=0)
    if name=='sources only':
        gain=u[0]-a;stat('AP reduced source advantage',delta,gain<0)
        stat('AP higher source advantage',delta,gain>=0)
for group in [has,~has]:print('n',sum(group),'median Neff',np.median(1/(h[group]**4).sum(2),axis=0))

# Check whether a degree-one function of the message alone recovers the sorted profile.
for k in ['p','q']:
    e,t=f[k][:,:,:49].astype(float).transpose(1,0,2)
    exact=np.sqrt(e);exact=exact/exact.sum(1,keepdims=True)
    loss=lambda v: .5*((np.sqrt(v)-np.sqrt(t))**2).sum(1)
    print(k,'H2 to sorted C. G L1 uniform',np.mean([loss(e),loss(exact),loss(1/49)],axis=1),'L1 better',np.mean(loss(exact)<loss(e)),'median Neff',np.median(1/(exact*exact).sum(1)))
