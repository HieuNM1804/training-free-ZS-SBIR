"""Does a change in geometry predict the change in wrong classes? Analysis only."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'shape_trace-plan.md')=='953516965d9557374da7cd500f1c7ba1e0392ac206814b03c9c0893852fb5c62'
f=np.load(d/'shape_trace.npz');r=np.load(d/'paired_rivals.npz');m=np.load(d/'paired_matched.npz');a=np.load(d/'radial_loss.npz')
assert f['code']==sha(p.with_name('shape_trace.py'))
s=r['s'];g=r['g'];y=r['y'];ap=m['ap'];P=a['x']/a['x'].sum(1,keepdims=True)
for k in ('s','g'):np.testing.assert_array_equal(f[k],r[k])
i,j=np.load(d/'paired_depth.npz')['pairs'].T
print(f['code'],f['gpu'],len(i));assert len(i)==35852 and np.all(s[i]==s[j])
def unit(z):return z/np.linalg.norm(z,axis=1,keepdims=True).clip(1.e-14)
def geo(z):
    M=z[:,0].sum(1);print('empty',sum(M==0));z=z/M[:,None,None].clip(1.e-14)
    m=z[:,0];o=z[:,1:].sum(2);j=z[:,1:]-o[:,:,None]*m[:,None,:]
    assert np.max(abs(j.sum(2)))<1.e-11
    return unit(m-m.mean(1,keepdims=True)),unit(o),unit(j.reshape(len(z),-1))
q=geo(f['sketch']);gallery=geo(f['photo']);neg=y[:,None]!=np.arange(25)
D=P[neg].reshape(len(y),24);D=(D[i]-D[j])*.5
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
vals=[]
for tag,bank,lab,wt in [('sketch',q,y,1/np.bincount(s)[s]),('photo',gallery,g,np.ones(len(g)))]:
    T=np.eye(25)[lab].T*wt
    for key,t,u in zip('LOJ',q,bank):
        rank=(rankdata((t@unit(T@u).T)[neg].reshape(len(y),24),axis=1)-1)/23
        vals.append(rank[i]-rank[j])
X=np.stack(vals,1);obs=np.einsum('ik,iuk->iu',D,X)
for bound in (1.,.025):
    mask=abs(ap[i]-ap[j]).max(1)<=bound;c=y[i[mask]];ids=s[i[mask]]
    w=1/np.bincount(ids)[ids];den=boot@np.bincount(c,w,minlength=25);assert den.min()>0
    print('Pairs',len(c),'sources',len(np.unique(ids)))
    def stat(z):
        a=np.bincount(c,w*z,minlength=25);lo,hi=np.quantile(100*(boot@a)/den,[.025,.975]);return '%.5f [%.5f, %.5f] %d'%(100*a.sum()/w.sum(),lo,hi,(a>0).sum())
    rng=np.random.default_rng(42);null=np.zeros((1000,6))
    for k in range(25):
        b=c==k;v=D[mask][b]*w[b,None];u=X[mask][b]
        table=np.einsum('ia,iub->abu',v,u,optimize=True);ordr=rng.random((1000,24)).argsort(1)
        assert np.allclose(np.trace(table,axis1=0,axis2=1),(obs[mask][b]*w[b,None]).sum(0))
        null+=table[np.arange(24)[None,:],ordr].sum(1)
    print('permuted center and SD',np.round(100*null.mean(0)/w.sum(),5),np.round(100*null.std(0)/w.sum(),5))
    cv=obs[mask];emp=w@cv
    for k,tag in enumerate(('sketch','photo')):
        a=cv[:,3*k:3*k+3]
        for h,nm in enumerate('LOJ'):
            print(tag,nm,stat(a[:,h]),'exceed',sum(null[:,k*3+h]>=emp[k*3+h]))
        print(tag,'J-L',stat(a[:,2]-a[:,0]),'J-O',stat(a[:,2]-a[:,1]))
