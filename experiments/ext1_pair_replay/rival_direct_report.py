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
from .rival_direct import pairs,attributable
assert sha(d/'rival_direct-plan.md')=='cc2e1821fd6a2051accb5ad2b2f484e06c649eeacccd343889d33a90b9b7f7fd'
ij=pairs(c,g,s,q);np.testing.assert_array_equal(ij,np.stack([i,j],1));assert len(ij)==2830
raw=np.stack([F,A],1);loss=raw.sum(2);near=(abs(loss[i]-loss[j])<=.05).all(1);assert near.sum()==537
b=N.T[q];h=b/b.sum(1,keepdims=True).clip(1);delta=(h[i]-h[j])[:,None,:]
C=cap(np.bincount(c)[y[i],None],b[i]+b[j])[:,None,:]
Z=50*((X[i,:2]-X[j,:2])*delta).sum(2)
D=Z-50*(np.minimum(C,raw[i])/loss[i,:,None]*np.maximum(0,delta)+np.minimum(C,raw[j])/loss[j,:,None]*np.maximum(0,-delta)).sum(2)

def assess(x):
    assert x.shape==(2830,2,2,25) and (x>=0).all()
    full=X[ij,:2,:];left=full-x;assert left.min()>-1e-7
    both,rest=[50*((u[:,0]-u[:,1])*delta).sum(2) for u in (x,left)]
    np.testing.assert_allclose(both+rest,Z,atol=1e-8);assert (rest>=D-1e-7).all()
    passed=True
    for name,m in [('all',i>=0),('matched',near)]:
        u,t,n=np.unique(s[i[m]],return_inverse=True,return_counts=True);k=c[u];G=np.zeros((25,6))
        np.add.at(G,k[t],np.c_[Z[m],both[m],rest[m]]/n[t,None]);J=w@np.bincount(k,minlength=25)
        R=(w@G)[J>0]/J[J>0,None];A0=np.vstack([G.sum(0)/len(u),np.quantile(R,[.025,.975],0)])
        np.testing.assert_allclose(A0[0,:2],[5.80254,5.94888] if name=='all' else [3.62176,3.7039],atol=1e-5)
        print(name,len(u),'F Gram, total, direct, remainder',np.round(A0,6));passed=passed and A0[1,-1]>0
    print('conditional Gram evidence',bool(passed))

def self_check():
    rng=np.random.default_rng(17)
    for _ in range(50):
        labels=rng.integers(0,5,21);gt=rng.integers(0,8,len(labels));qt=rng.integers(0,8,6)
        sample=np.array([[a,b] for a in range(6) for b in range(a+1,6)])
        cost=rng.random((2,len(qt),len(labels)));result=attributable(cost,labels,gt,qt,sample)
        expected=np.zeros_like(result)
        for k,(a,b) in enumerate(sample):
            for j0,lab in enumerate(labels):
                if gt[j0] in {qt[a],qt[b]}:
                    for side,idx in enumerate((a,b)):
                        expected[k,side,:,lab]+=cost[:,idx,j0]/cost[:,idx].sum(1)
        np.testing.assert_allclose(expected,result,rtol=0,atol=1e-12)
    print('750 synthetic pairs verified, zero direct attribution control below')
    assess(np.zeros((len(ij),2,2,25)))

if __name__=='__main__':
    import sys
    if '--test' in sys.argv:self_check()
    else:
        r=np.load(d/'rival_direct.npz');a,b=r['pairs'].T
        assert sha(p.with_name('rival_direct.py'))==r['code'] and r['err']<1e-7
        assert r['ref']==sha(d/'gram_common.npz') and r['text']==sha(d/'word_collision.npz')
        np.testing.assert_array_equal(r['pairs'],ij)
        print(sha(d/'rival_direct.npz'),r['gpu'],r['err']);assess(r['x'])
