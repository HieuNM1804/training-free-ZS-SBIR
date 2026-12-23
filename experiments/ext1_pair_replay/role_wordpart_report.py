"""Isolate the selected word from the other omissions in its panel."""
from hashlib import sha256
from pathlib import Path
import numpy as np,io,contextlib
with contextlib.redirect_stdout(io.StringIO()):
    from experiments.ext1_pair_replay.role_wordfold_report import vocab,names,d,n
p=Path(__file__).resolve()
def sha(x):return sha256(x.read_bytes()).hexdigest()
f=np.load(d/'role_wordpart.npz');r=np.load(d/'role_wordfold.npz')
assert sha(d/'role_wordpart-plan.md')=='911e9d7394be93f482e41a3ad6b69bc522cfeb1995c7065d313234a78fb6762a'
assert f['code']==sha(p.with_name('role_wordpart.py')) and f['err']<1e-6
for k in ('ang','rm','spec','ev','ck','ref','ids','n','sums'):np.testing.assert_array_equal(f[k],r[k])
g=np.load(d/'native_support.npz');y=g['g'][g['s']];np.testing.assert_equal(np.bincount(y),n)
X=f['ap'].astype(float)*100;assert X.shape==(2,14179,4,2)
assert X.min()>=0 and X.max()<100.0001
match=np.array(vocab)[f['word']]==names[y]
print(f['gpu'],sha(d/'role_wordpart.npz'),f['err'])
F,S,C,P=X[1].transpose(1,0,2)
A=(F-S+C-P)/2;B=(F-C+S-P)/2
np.testing.assert_allclose(A+B,F-P,atol=1e-8)
for k,m in [('all',y>=0),('exact',match),('other',~match)]:
    v=np.bincount(y[m],minlength=25);j=v>0
    w=np.random.default_rng(42).multinomial(int(j.sum()),np.ones(j.sum())/j.sum(),5000)
    print(k,m.sum(),j.sum(),np.round(X[1,m].mean(0).flatten(),5))
    for tag,x in [('singleton',A),('collateral',B),('excess',A-B),('order',F-X[0,:,0]),('order without first',S-X[0,:,1]),('interaction',F-X[0,:,0]-S+X[0,:,1])]:
        t=np.stack([np.bincount(y[m],u[m],minlength=25)[j] for u in x.T],axis=1)
        lo,hi=np.quantile(w@t/(w@v[j])[:,None],[.025,.975],axis=0)
        print(tag,' '.join('%+.4f [%.4f,%.4f] %d'%z for z in zip(t.sum(0)/m.sum(),lo,hi,(t>0).sum(0))))

# Post hoc checks of transfer across class weights and source-controlled contrasts.
# No oracle labels enter either ranking.
L=F-S;src=g['s'];lab=g['g'];N=len(lab)
assert len(np.unique(src))==2500
masks=[np.bincount(src[m],minlength=N) for m in (match,~match)]
joint=(masks[0]>0)&(masks[1]>0)

def by_source(values,hit):
    mask=match if hit else ~match
    return np.stack([np.bincount(src[mask],v[mask],minlength=N)[joint] for v in values.T],axis=1)/masks[int(not hit)][joint,None]

def summarize(label,X,keys):
    count=np.bincount(keys,minlength=25);keep=count>0
    t=np.stack([np.bincount(keys,u,minlength=25)[keep] for u in X.T],axis=1)
    w=np.random.default_rng(42).multinomial(int(keep.sum()),np.full(keep.sum(),1/keep.sum()),5000)
    lo,hi=np.quantile((w@t)/(w@count[keep])[:,None],[.025,.975],axis=0)
    print(label,len(X),keep.sum(),' '.join('%+.5f [%.5f,%.5f] %d'%v for v in zip(t.sum(0)/len(X),lo,hi,(t>0).sum(0))))

assert np.isfinite(L).all()
print('overlap sketches',joint[src].sum(),'of',len(src))
for h in [True,False]:summarize('matched source top benefit '+str(h),by_source(L,h),lab[joint])
summarize('matched source contrast',by_source(L,True)-by_source(L,False),lab[joint])
summarize('fixed exact spelling rule gain',(-L)*(~match[:,None]),y)
summarize('per query binary oracle gain',np.maximum(-L,0),y)
summarize('top benefit exact classes',L[match],y[match])
summarize('top benefit other',L[~match],y[~match])
print('positive, zero, negative query counts for full minus deletion',[(int((v>0).sum()),int((v==0).sum()),int((v<0).sum())) for v in L.T])

# Exact empirical ceiling on a keep/drop policy with these two fixed rankings.
best=np.maximum(F,S)
np.testing.assert_allclose((best-F).mean(0),np.maximum(-L,0).mean(0),atol=1e-12)
assert np.all(best>=F) and np.all(best>=S)
print('best binary',best.mean(0).round(6),'class mean upper gain',np.round(np.stack([np.bincount(y,w)/n for w in (best-F).T]).mean(1),6))
