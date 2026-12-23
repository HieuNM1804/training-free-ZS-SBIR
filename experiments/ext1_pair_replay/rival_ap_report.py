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
from collections import defaultdict
assert sha(d/'rival_budget-plan.md')=='b5958bef69447e1ab5e37d7feadbe726a1effba9599f9f5d724c927667757493'
assert sha(d/'hub.npz')=='462df9d65107a68c7a020f0ac216d3a465eaecf4f828967a15020567e1f32baa'
assert sha(d/'gram_common.npz')=='4c2f0ceb45e429010e4a258bbffc988a4b9180299b0732cfc1e39012e446395d'
hub=np.load(d/'hub.npz');D=hub['cost'][2];np.testing.assert_allclose(1-A.sum(1),hub['ap'][:,2],atol=1e-10)
B=np.zeros((25,25,601));P=np.bincount(c);L=A.sum(1)
for k in range(25):np.add.at(B[k],(c,g),D[k]*sum(y==k))
assert abs(B.sum(2)-np.stack([A[y==k].sum(0) for k in range(25)])).max()<1e-9
assert sha(d/'basis.npz')=='ff73d8d089149f93ae7ab4ef600a75f1e82d3bd8aa1b706f608d9117255b4400'
metrics=np.load(d/'basis.npz')['x'][0,:,2].astype(float);top=np.rint(100*metrics[:,1]).astype(int)
assert abs(metrics[:,0]+A.sum(1)-1).max()<2e-7 and abs(top-100*metrics[:,1]).max()<1e-5
from functools import lru_cache
@lru_cache(None)
def bound(P,K,h,loss,T=100,G=len(c)):
    # Relax the order constraints, but preserve AP and the known number of hits in top T.
    m=T-h; j=np.arange(1,P+1,dtype=float)
    lo=np.where(j<=h,0,m); hi=np.where(j<=h,m,G-P)
    t=np.clip(K,lo,hi); orig=t/(j+t); best=np.minimum(K,t)/(j+t)
    excess=P*loss-orig.sum()
    if excess<=0:return max(0.,(best.sum()+excess)/P)+1e-11
    # For extra loss beyond the peaks, pay K/j, cheapest at the last hits.
    cap=(hi/(j+hi)-orig)[::-1];assert excess<cap.sum()+1e-8
    paid=np.clip(excess-(np.cumsum(cap)-cap),0,cap)
    return max(0.,(best.sum()-paid@(K/j[::-1]))/P)+1e-11
for order in product(range(3),repeat=8):
 a=np.array(order);m=a==0;pos=m.sum();k=(a==1).sum()
 if not pos:continue
 loss=np.mean(((a!=0).cumsum()/np.arange(1,9))[m]);r=np.mean(((a==1).cumsum()/np.arange(1,9))[m])
 for T in range(9):assert r<=bound(pos,k,m[:T].sum(),loss,T,len(a))
print('all eight-item orders passed, AP and precision constrained')
def greedy(a,m):
 r=0.
 for h,t in sorted(a,reverse=True):
    if h<=0 or m<=0:break
    v=min(t,m);r+=v*h;m-=v
 return r
for u in product(range(-1,3),repeat=3):
 for m in range(7):assert greedy(zip(u,[1,2,3]),m)==max(sum(a*b for a,b in zip(v,u)) for v in product(range(2),range(3),range(4)) if sum(v)<=m)
near=(abs(F[i].sum(1)-F[j].sum(1))<=.05)&(abs(L[i]-L[j])<=.05)
for name,R,M in [('full',N,i>=0),('matched',N,near),('no singleton',N*(N>1),i>=0)]:
 h=R.T[q];v=h.sum(1)>0;h=h/h.sum(1,keepdims=True).clip(1);t=M&v[i]&v[j];a,b=i[t],j[t];n=np.bincount(s[a]);cnt=np.bincount(c[n.nonzero()[0]],minlength=25);Z=np.zeros((25,3));Q=defaultdict(lambda:defaultdict(float))
 for l,r in zip(a,b):
    k=y[l];z=50*(h[l]-h[r])/n[s[l]];Z[k,0]+=(X[l,1]-X[r,1])@z
    for f in np.flatnonzero(z):
        u=l if z[f]>0 else r;words=[q[l],q[r]]
        Z[k,1]+=abs(z[f])*min(A[u,f],bound(P[k],N[f,words].sum(),top[u],L[u]))/L[u]
        for o in words:
            if N[f,o]:
                Q[k,f,o][l]+=z[f]/L[l];Q[k,f,o][r]-=z[f]/L[r]
 for (k,f,o),vals in Q.items():
    items=[(v,min(A[u,f],bound(P[k],N[f,o],top[u],L[u]))) for u,v in vals.items()]
    Z[k,2]+=greedy(items,B[k,f,o]+1e-11)
 stats=np.column_stack([Z[:,0],Z[:,0]-Z[:,1],Z[:,0]-Z[:,2],Z[:,0]-Z[:,1:].min(1)])
 J=w@cnt;U=(w@stats)[J>0]/J[J>0,None]
 print(name,len(a),cnt.sum(),int((cnt>0).sum()),'observed, AP+top100, budget, tighter')
 print(np.round(np.vstack([stats.sum(0)/cnt.sum(),np.quantile(U,[.025,.975],0)]),6));print('positive',(stats>0).sum(0))
