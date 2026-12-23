from pathlib import Path
import hashlib,numpy as np
here=Path(__file__).resolve();d=here.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
f=d/'route_site.npz';R=np.load(f)
assert sha(f)=='7b24646c2e50a12dbc85554315f778787b701ad61291144ea265b995bfed8f15'
assert R['code']==sha(here.with_name('route_site.py')) and R['ref']==sha(d/'amplify.npz')
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
x=R['x'];assert x.shape==(2,2,2,25,6,6) and R['err']<1e-5
assert np.allclose(x[1,:,:,:,5,5].reshape(4,25),np.load(d/'amplify.npz')['x'][0],atol=1e-6)
assert np.max(abs(x[:,:,:,:,:3,:3].sum((-2,-1))-x[:,:,:,:,5,5]))<1e-7
v=np.einsum('abclij,kl->abckij',x,W)/25
for mode in (0,1):
    for space in (0,1):
        t=v[space,mode];q=t[:,:,:3,:3].sum(3)/t[:,:,5,5,None];print(mode,space,'U C H shares',q[:,0]);a=t.diagonal(axis1=-2,axis2=-1)[:,:,3:];assert (a>0).all();r=a[1]/a[0]
        for k,u in [('H-.5',q[1,:,2]-.5),('H diff',q[1,:,2]-q[0,:,2]),('U',r[:,0]),('C',r[:,1]),('all',r[:,2]),('a-m',r[:,2]-r[:,1])]:print(k, np.round([u[0],*np.quantile(u,[.025,.975])],6))
        if not space:before=r[:,2]
    u=r[:,2]-before;print('after-before',np.round([u[0],*np.quantile(u,[.025,.975])],6))

print('secondary decomposition after projection')
for k,tag in enumerate(['common','differential']):
    a=v[1,0,k].diagonal(axis1=-2,axis2=-1)[:,3:]
    for label,u in zip(['u','m','a','m-u','a-m','a-u'],[*a.T,a[:,1]-a[:,0],a[:,2]-a[:,1],a[:,2]-a[:,0]]):
        print(tag,label,np.round([u[0],*np.quantile(u[1:],[.025,.975])],6))
