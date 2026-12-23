from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'rival_word-plan.md')=='fa16bdde5db6c5b38b140503194cb7cf6b7c0b428a92fa3dd13c5e129f29c1d4'
z=np.load(d/'word_collision.npz');c,g,s,y,q=[z[k] for k in ('gl','gt','src','y','qt')]
i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T;assert (s[i]==s[j]).all()
N=np.zeros((25,601),int);np.add.at(N,(c,g),1);m=(N[y,q]==0)&(N.sum(0)[q]>0);assert m.sum()==3217
M=m[i]&m[j]&(q[i]!=q[j]);i,j=i[M],j[M]
F,_,A=np.load(d/'gram_common.npz')['x'];X=np.stack([F,A,z['cost']],1);X=X/X.sum(2,keepdims=True)
r=np.random.default_rng(42);w=r.multinomial(25,np.ones(25)/25,5000)
assert sha(d/'rival_bound-plan.md')=='c720e7b96389cbfa264ee700345bf9665fa982baa53eb49f79a461eb285b9d37'
from itertools import product
H=np.r_[0.,np.cumsum(1/np.arange(1,len(c)+1))]
def cap(P,K):return K*(H[P+K]-H[K])/P
for order in product(range(3),repeat=8):
 a=np.array(order);P=sum(a==0);K=sum(a==1)
 if P:assert np.mean(((a==1).cumsum()/np.arange(1,9))[a==0])<=cap(P,K)+1e-13
raw=np.stack([F,A,z['cost']],1);loss=raw.sum(2);near=abs(loss[i]-loss[j])<=.05
b=N.T[q];g0=b/b.sum(1,keepdims=True).clip(1);delta=(g0[i]-g0[j])[:,None,:]
C=cap(np.bincount(c)[y[i],None],b[i]+b[j])[:,None,:]
Z=50*((X[i]-X[j])*delta).sum(2)
D=Z-50*(np.minimum(C,raw[i])/loss[i,:,None]*np.maximum(0,delta)+np.minimum(C,raw[j])/loss[j,:,None]*np.maximum(0,-delta)).sum(2)
assert (D<=Z+1e-10).all()
print('F Gram W0. observed, lower bound, 2.5 and 97.5 percentiles of bound')
for name,T in [('full',i>=0),('matched',near[:,:2].all(1)),('singleton',(b[i].sum(1)==1)&(b[j].sum(1)==1))]:
 a=i[T];u,t,n=np.unique(s[a],return_inverse=True,return_counts=True);k=c[u];val=np.zeros((len(u),6))
 np.add.at(val,t,np.c_[Z[T],D[T]]/n[t,None]);G=np.zeros((25,6));np.add.at(G,k,val)
 cnt=np.bincount(k,minlength=25);J=w@cnt;U=(w@G)[J>0]/J[J>0,None]
 print(name,len(a),len(u),len(np.unique(k)),(G[:,3:]>0).sum(0));print(np.round(np.vstack([val.mean(0).reshape(2,3),np.quantile(U[:,3:],[.025,.975],0)]),5))
