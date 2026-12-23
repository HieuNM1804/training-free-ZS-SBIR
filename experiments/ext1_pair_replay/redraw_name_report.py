"""Limits on suppressing the same source-selected token across independent redraws."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'redraw_name-plan.md')=='dedbad6c89578c2771fb0b2bfdbecb2fb752ca73eb5b616a10a471332dfb4ba6'
r=np.load(d/'native_support.npz');f=np.load(d/'refine_pivotal.npz')
h=np.load(d/'refine_audit.npz');g=r['g'];s=r['s'];y=g[s];n=len(s)
for a,src in [(f,'refine_pivotal'),(h,'refine_audit')]:
    assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name(src+'.py'))
    print(src,a['gpu'],sha(d/(src+'.npz')))
x=f['x'].astype(float)
np.testing.assert_allclose(x[:,0],h['candidate'][:,:2],atol=1.e-6,rtol=0)
a,b,c=x[:,:,0].T
w,z=f['idx'].T
top=h['candidateqt'];v=f['share'][:,0]
D=a-b;E=a-c
B=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
def report(label,t):
    lo,hi=np.quantile(100*t[1:],[.025,.975])
    print(label,'%+.6f [%.6f, %.6f]'%(100*t[0],lo,hi))
    return t[0],lo
def stat(label,t,labels=y,weight=None):
    if weight is None:weight=np.ones(len(t))
    num=np.bincount(labels,t*weight,minlength=25);den=np.bincount(labels,weight,minlength=25)
    return report(label,(B@num)/(B@den))
def group(id0):
    idx=np.unique(id0,return_inverse=True)[1].reshape(-1)
    return np.bincount(idx,-D).clip(min=0)
one=(-D).clip(min=0);two=(-E).clip(min=0)
stat('first helps',D.clip(min=0));stat('first harms',one)
stat('first harmful fraction',D<0);stat('second harms',two)
best=np.maximum(one,two)
np.testing.assert_allclose(np.maximum.reduce([a,b,c])-a,best,rtol=0,atol=1e-13)
m,lo=stat('choose first, second, or neither',best)
print('ceiling >=1.5 and CI positive',m>=.015 and lo>0)
# The same token may be selected in different categories. Re-solve each grouped decision.
idx=np.unique(w,return_inverse=True)[1].reshape(-1)
table=np.zeros((25,idx.max()+1));np.add.at(table,(y,idx),-D)
den=B@np.bincount(y)
token=np.concatenate([np.maximum(block@table,0).sum(1) for block in np.array_split(B,25)])/den
by_class=(B@np.maximum(table,0).sum(1))/den
g0=s.astype(np.int64)*33121+w
groupid=np.unique(g0,return_inverse=True)[1].reshape(-1)
pos=np.bincount(groupid,D.clip(min=0))
neg=np.bincount(groupid,one)
gclass=y[np.unique(g0,return_index=True)[1]]
by_source=(B@np.bincount(gclass,np.maximum(neg-pos,0),minlength=25))/den
each=(B@np.bincount(y,one))/den
assert np.all(np.diff(np.stack([token,by_class,by_source,each]),axis=0)>=-1e-11)
assert abs(group(g0).sum()/n-by_source[0])<1e-12
assert abs(group(w).sum()/n-token[0])<1e-12
for label,t in [('token',token),('class and token',by_class),('source and token',by_source),
                ('conflict across redraws',each-by_source),('across sources',by_source-by_class),('across classes',by_class-token)]:report(label,t)
pairs=[]
for j in np.unique(s):
    sel=np.flatnonzero(s==j)
    pairs.append(sel[np.stack(np.triu_indices(len(sel),1),1)])
i,j=np.concatenate(pairs).T
assert len(i)==35852 and np.all(s[i]==s[j])
same=w[i]==w[j]
for label,ok in [('all',s[i]==s[j]),('same contribution',same),('also same top',same&(top[i]==top[j])),
    ('both vote for w',same&(top[i]==w[i])&(top[j]==w[j])),('same first and second',same&(z[i]==z[j]))]:
    u=i[ok];t=j[ok];weight=1./np.bincount(s[u])[s[u]]
    print(label,len(u),'pairs',np.unique(s[u]).size,'sources')
    def sub(key,val):return stat(key,val,y[u],weight)
    delta=np.sign(a[u]-a[t]);order=np.sign(v[u]-v[t])
    sub('opposite signs',(D[u]*D[t])<0)
    sub('gain from negative effects',(one[u]+one[t])/2)
    sub('absolute AP gap',abs(a[u]-a[t]))
    for tag,v0 in [('full',a),('removed',b),('difference',D)]:
        gap=v0[u]-v0[t]
        sub(tag+' along share',order*gap)
        if tag!='full':sub(tag+' along AP',delta*gap)
    np.testing.assert_allclose(abs(a[u]-a[t]),delta*(b[u]-b[t]+D[u]-D[t]),rtol=0,atol=1e-12)
    if label=='same first and second':sub('second along AP',delta*(E[u]-E[t]))

