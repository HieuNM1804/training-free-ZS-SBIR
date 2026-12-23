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
assert sha(d/'rival_pairs-plan.md')=='326c14d140f24432b8c8bf8f24f8b35a7ccead0ef90fbdf96527c850f2d0c6f8'
assert sha(d/'corners.npz')=='03cc3ce1539f0e6566f646ad98900bb08963157a688f5db4d124276e077e5820'
raw=np.load(d/'corners.npz')['x'][:,:,:,1].transpose(1,0,2)
loss=raw.sum(2,keepdims=True);assert loss[np.r_[i,j]].min()>0
near=(abs(F[i].sum(1)-F[j].sum(1))<=.05)&(abs(A[i].sum(1)-A[j].sum(1))<=.05)
assert near.sum()==537
b=N.T[q];h=b/b.sum(1,keepdims=True).clip(1);delta=(h[i]-h[j])[:,None,:]
C=(b[i]+b[j])[:,None,:]/(len(c)-np.bincount(c)[y[i],None,None]);print('columns 01 10 11 00. contrasts S0 S1 P0 P1')
for label,den in [('share',loss),('absolute',np.ones_like(loss))]:
 Z=50*((raw[i]/den[i]-raw[j]/den[j])*delta).sum(2)
 def budget(u):
    return 50*(np.minimum(C,raw[i])/den[i]*np.maximum(0,u)+np.minimum(C,raw[j])/den[j]*np.maximum(0,-u)).sum(2)
 low=Z-budget(delta);high=Z+budget(-delta)
 gap=low[:,[1,2,0,2]]-high[:,[3,0,3,1]]
 for name,T in [('full',i>=0),('matched',near)]:
    a=i[T];u,t,n=np.unique(s[a],return_inverse=True,return_counts=True);k=c[u];val=np.zeros((len(u),12))
    np.add.at(val,t,np.c_[Z[T],low[T],gap[T]]/n[t,None]);G=np.zeros((25,12));np.add.at(G,k,val)
    J=w@np.bincount(k,minlength=25);U=(w@G)[J>0]/J[J>0,None]
    print(label,name,'mean lower2.5 upper97.5 for observed, lower, gap');print(np.round(np.vstack([val.mean(0),np.quantile(U,[.025,.975],0)]).reshape(3,3,4).transpose(1,0,2),6))
