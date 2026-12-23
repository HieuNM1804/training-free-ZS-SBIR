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

assert sha(d/'shape_retention-plan.md')=='a04d12760bed3d1cb8d4d6b6458e0b57f1a4ed342edf133bdfd2a8e8e279fd3e'
A=q[2];B=gallery[2];J=np.zeros(len(y));raw=np.load(d/'radial.npz')
np.testing.assert_array_equal(raw['src'],s);R=raw['a'][3,:,2].astype(float)
for cls in range(25):
    a=y==cls;b=g[ss]==cls;u=A[a]@B[ss[b]].T;t=(A[a]*B[s[a]]).sum(1,keepdims=True)
    wrong=s[a,None]!=ss[b][None,:];assert (wrong.sum(1)==99).all()
    J[a]=((np.sign(t-u)*wrong).sum(1)/99+1)/2
pred=np.load(d/'redraw_peak.npz')['x'].argmax(2)==y[:,None];bad=~pred.any(1);good=pred[:,-1];assert bad.sum()==2032
v=np.stack((R,J,J-R,ap[:,0]),1)
def report(ids,vals,w):
    c=y[ids];den=boot@np.bincount(c,w,minlength=25);assert den.min()>0
    print('N',len(ids),len(np.unique(s[ids])))
    for nm,z in zip(('R','J','J-R','AP'),vals.T):
        t=np.bincount(c,w*z,minlength=25);lo,hi=np.quantile(100*(boot@t)/den,[.025,.975]);print(nm,'%.5f [%.5f, %.5f] %d'%(100*t.sum()/w.sum(),lo,hi,(t>0).sum()))
for mask in (y>=0,bad,~bad):report(np.where(mask)[0],v[mask],np.ones(mask.sum()))
s1=np.r_[i,j];s2=np.r_[j,i];ok=good[s1]&bad[s2];u=s1[ok];w=s2[ok];assert len(u)==5903
report(u,v[u]-v[w],1/np.bincount(s[u])[s[u]])
