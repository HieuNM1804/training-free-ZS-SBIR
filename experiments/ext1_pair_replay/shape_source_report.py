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

assert sha(d/'shape_source-plan.md')=='f240c5b5756613d758a844a28538a62730fa401432740b91556b73843d831c00'
ss,inv,count=np.unique(s,return_inverse=True,return_counts=True);inv=inv.ravel();assert np.all(np.bincount(g[ss])==100)
assert (count==1).sum()==1
for k,tag in enumerate('LOJ'):
    A=q[k];B=gallery[k];Y=np.zeros((len(ss),A.shape[1]));np.add.at(Y,inv,A)
    vals=[]
    for bank,labels in [(Y/count[:,None],g[ss]),(B[ss],g[ss]),(B,g)]:
        T=unit(np.eye(25)[labels].T@bank);rank=(rankdata((A@T.T)[neg].reshape(len(y),24),axis=1)-1)/23
        vals.append(((rank[i]-rank[j])*D).sum(1))
    def stat(z):
        a=np.bincount(c,w*z,minlength=25);lo,hi=np.quantile(100*(boot@a)/den,[.025,.975]);return '%.4f [%.4f, %.4f] %d'%(100*a.sum()/w.sum(),lo,hi,(a>0).sum())
    for bound in (1.,.025):
        mask=abs(ap[i]-ap[j]).max(1)<=bound;c=y[i[mask]];ids=s[i[mask]]
        w=1/np.bincount(ids)[ids];den=boot@np.bincount(c,w,minlength=25)
        print(tag,bound,'S, P, S-P, P-all',*[stat(z[mask]) for z in [vals[0],vals[1],vals[0]-vals[1],vals[1]-vals[2]]])
    for label,bank,pos in [('S',unit(Y),unit(Y[inv]-A)),('P',B[ss],B[s])]:
        rank=np.zeros(len(y))
        for cls in range(25):
            a=y==cls;b=g[ss]==cls;u=A[a]@bank[b].T;t=(A[a]*pos[a]).sum(1,keepdims=True)
            wrong=s[a,None]!=ss[b][None,:];assert (wrong.sum(1)==99).all()
            rank[a]=((np.sign(t-u)*wrong).sum(1)/99+1)/2
        c=y[i];w=1/np.bincount(s[i])[s[i]];den=boot@np.bincount(c,w,minlength=25)
        print(tag,label,'pair win, AP by geometric win',stat(.5*(rank[i]+rank[j])),stat(np.sign(rank[i]-rank[j])*(ap[i,0]-ap[j,0])))
