"""Equal class-pair comparison on the stored 1024 x 1024 Ext-1 diagnostic sample."""
from pathlib import Path
from hashlib import sha256
import numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
f=d/'cls_vote.npz'
assert sha256(f.read_bytes()).hexdigest()=='f0d82e2a30b1900bbae6b3a94a0ca681361795ec46fe6106c17309c6e69e4ed0'
a=np.load(f);assert tuple(a['keys'][:2])==('native','no_final_mlp')
y,c=a['y'],a['c'];I,J=np.triu_indices(25,1)
w=np.random.default_rng(42).multinomial(25,[.04]*25,5000)
W=w[:,I]*w[:,J];W=np.vstack([np.ones(300),W]);W/=W.sum(1,keepdims=True)
Q,P=a['X'][0].astype(float),a['G'].astype(float)
def norm(x):return np.linalg.norm(x,axis=-1,keepdims=True)
def unit(x):return x/norm(x)
U=np.stack([Q[y==i].mean(0) for i in range(25)])
V=np.stack([P[c==i].mean(0) for i in range(25)])
assert a['keys'][6]=='no_ln_post_bias'
R=a['X'][6].astype(float)
# A common affine bias must lie in every span(native, bias-free).
# Recover its ray from two stored probes for a diagnostic, never a descriptor.
def axis(i,j):
    u=unit(R[i]);v=unit(R[j]);z=unit(Q[j]-(Q[j]@v)*v)
    def reject(x):return x-(x@v)*v-(x@z)*z
    h=reject(u);return unit(Q[i]-u*(reject(Q[i])@h)/(h@h))
b=axis(0,1);print('replicate cosine',round(float(b@axis(2,3)),10))
def remove(x):return x-np.outer(x@b,b)
err=norm(unit(remove(Q))-unit(remove(R))).max();print('max normalized residual %.2e'%err);assert err<1e-5
for vec in (U.mean(0)+V.mean(0),U.mean(0)-V.mean(0)):
    print('squared overlap',round(float((unit(vec)@b)**2),6))
# Work in coordinates with equal transverse length, so variations in norm cannot drive rank.
L=norm(remove(R)).ravel();z=R@b/L;X=unit(remove(R));G=unit(P)
np.testing.assert_allclose(unit(X+np.outer(z,b)),unit(R),atol=1e-10)
raw=X@G.T;dot=G@b;mean=np.array([z[y==k].mean() for k in range(25)])
print('axial coordinate mean and std',np.round([z.mean(),z.std()],6))
rows=[]
for i,j in zip(I,J):
    base=(mean.sum()-mean[i]-mean[j])/23
    def vote(k,l):
        h=y==k;r=c==k;t=c==l
        diff=raw[h][:,r,None]-raw[h][:,None,t];axis=dot[r,None]-dot[None,t]
        def acc(alpha):
            v=diff+alpha*axis
            return 50*((v>0).mean()+.5*(v==0).mean())
        return np.array([acc(0),acc(base),acc(z[h,None,None]-base),acc(z[h,None,None])])
    rows.append(vote(i,j)+vote(j,i))
x=np.array(rows);A,B,C,D=x.T
np.testing.assert_allclose([A.mean(),D.mean()],[82.41418,83.09318],atol=1e-5,rtol=0)
print('projected constant centered actual',np.round(x.mean(0),6))
for tag,t in [('constant',B-A),('varying',D-B),('centered',C-A),('constant attribution',(B-A+D-C)/2),('varying attribution',(C-A+D-B)/2),('interaction',D+A-B-C)]:
    r=W@t;print(tag,round(r[0],6),np.round(np.quantile(r[1:],[.025,.975]),6),int((t>0).sum()))
