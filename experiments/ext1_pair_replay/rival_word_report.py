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
R=np.zeros_like(N);r=np.random.default_rng(42)
for k in range(25):
 a=r.permutation(np.flatnonzero(c==k));np.add.at(R[k],g[a[::2]],1)
print('units percentage points. order F Gram W0')
for key,B in [('full',N),('no singleton',N*(N>1)),('split A',R),('split B',N-R)]:
 h=B.T[q];valid=h.sum(1)>0
 if key.startswith('split'):valid=(R.sum(0)[q]>0)&((N-R).sum(0)[q]>0)
 T=valid[i]&valid[j];a,b=i[T],j[T];h=h/h.sum(1,keepdims=True).clip(1)
 u,t,n=np.unique(s[a],return_inverse=True,return_counts=True);k=c[u];val=np.zeros((len(u),3))
 np.add.at(val,t,50*((X[a]-X[b])*(h[a]-h[b])[:,None,:]).sum(2)/n[t,None]);Z=np.zeros((25,3));np.add.at(Z,k,val)
 cnt=np.bincount(k,minlength=25);D=w@cnt;U=(w@Z)[D>0]/D[D>0,None]
 print(key,len(a),len(u),len(np.unique(k)),(Z>0).sum(0));print(np.round(np.stack([val.mean(0),*np.quantile(U,[.025,.975],0)]),5))
