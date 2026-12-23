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
assert sha(d/'rival_match-plan.md')=='32e1dc2fa5a1678c5903751f479abe343d9114a4fc415019583276920eefdb24'
raw=np.stack([F,A,z['cost']],1);loss=raw.sum(-1);near=abs(loss[i]-loss[j])<=.05
print('order F Gram W0');print('total cost in predicted classes',100*(raw*(N.T[q,None,:]>0)*m[:,None,None]).sum((0,2))/len(y))
for key,B in [('full',N),('no singleton',N*(N>1))]:
 h=B.T[q];valid=h.sum(1)>0;h=h/h.sum(1,keepdims=True).clip(1)
 for criterion,E in [('Gram',near[:,1]),('both',near[:,:2].all(1)),('W0',near[:,2])]:
  T=valid[i]&valid[j]&E;a,b=i[T],j[T]
  u,t,n=np.unique(s[a],return_inverse=True,return_counts=True);k=c[u];val=np.zeros((len(u),3))
  np.add.at(val,t,50*((X[a]-X[b])*(h[a]-h[b])[:,None,:]).sum(2)/n[t,None]);Z=np.zeros((25,3));np.add.at(Z,k,val)
  cnt=np.bincount(k,minlength=25);D=w@cnt;U=(w@Z)[D>0]/D[D>0,None]
  print(key,criterion,len(a),len(u),len(np.unique(k)),(Z>0).sum(0));print(np.round(np.stack([val.mean(0),*np.quantile(U,[.025,.975],0)]),5))
