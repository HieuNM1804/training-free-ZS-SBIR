"""When the top-two label order is inverted, test cross-domain transfer and AP cost."""
from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'route_reversal-plan.md')=='37c999a9bfdcd37b36ccdd392678c641b6a251f3b71d94ad021dd2db77f5b450'
r=np.load(d/'native_support.npz');f=np.load(d/'route_reversal.npz')
for t,c in [('code','route_reversal'),('nt','native_ties'),('rm','refine_measure'),('rt','route_transfer')]:
    assert f[t]==sha(p.with_name(c+'.py'))
assert f['ref']==sha(d/'native_support.npz') and f['err'][0]<1.e-10 and f['err'][1:].max()<1.e-5
print(f['gpu'],f['code'],sha(d/'route_reversal.npz'),'details',f['details'],'errors',f['err'])
g=r['g'];s=r['s'];y=g[s];n=np.bincount(y)
t=f['term'];assert t.shape==(25,10) and np.isfinite(t).all()
ref=np.load(d/'event_cross.npz')['x'][:,:,1].sum(1)
np.testing.assert_allclose(t[:,0],np.bincount(y,ref),rtol=0,atol=1.e-8)
assert (t[:,8]>=0).all() and (t[:,9]+1e-12>=t[:,8]).all()
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(tag,a,b,show=True,scale=1.):
    if not b.sum():return np.nan,np.nan,np.nan
    den=B@b;ok=den>0
    lo,hi=np.quantile((B@a)[ok]*scale/den[ok],[.025,.975])
    val=a.sum()*scale/b.sum()
    if show:print(tag,'%+.6f [%.6f, %.6f] n=%d'%(val,lo,hi,round(b.sum())))
    return val,lo,hi
for j,name in enumerate(['AP','pool','swap','remove #2 z','remove #1 O','remove #1 E','remove #1 union','remove #1 z','ceiling pool','ceiling choose']):
    stat(name,t[:,j],n,scale=100.)
print('pool ceiling gate',100*t[:,8].sum()/n.sum()>=1.5)
gate={2:[],4:[]}
for key,num in [('q',n),('g',np.bincount(g))]:
    X=f[key]
    assert X.shape==(4,5,25,26 if key=='q' else 20) and np.isfinite(X).all()
    np.testing.assert_array_equal(X[:,:,:,0],np.broadcast_to(num,X[:,:,:,0].shape))
    assert (X[:,:,:,4]<=num).all() and (X[:,:,:,8]<=X[:,:,:,4]).all()
    for k,name in enumerate(['O','E','union','z']):
        print(key,name)
        print('probe flip% Y_flip fracY<0 gap_flip Y_flip_close')
        for j,tag in enumerate(['U','N','F','N-U','F-U']):
            v=X[k,j].T
            avg=lambda h,b:stat('',v[h],v[b],False)[0]
            print(tag,*np.round([100*avg(4,0),avg(5,4),avg(6,4),avg(7,4),avg(9,8)],6))
            if j in (2,4):
                _,lo,hi=stat(tag+' Y',v[5],v[4])
                if k==2:gate[j].append(hi<0)
                stat(tag+' Y close',v[9],v[8])
                h=16 if key=='q' else 14
                stat(tag+' matched Y diff',v[h+1],v[h])
                stat(tag+' matched gap absolute diff',v[h+2],v[h])
                if key=='q':
                    stat(tag+' removal weighted by all queries',v[11],num,scale=100.)
                    stat(tag+' matched removal diff',v[19],v[16],scale=100.)
                    stat(tag+' matched AP diff',v[20],v[16],scale=100.)
                    stat(tag+' same source gap absolute diff',v[23],v[21])
                    stat(tag+' same source removal diff',v[24],v[21],scale=100.)
                    stat(tag+' same source AP diff',v[25],v[21],scale=100.)
                    if k==3:
                        for pos,label in [(13,'pool'),(14,'swap'),(15,'remove #2')]:
                            stat(tag+' '+label+' weighted by all queries',v[pos],num,scale=100.)
print('negative Y in both domains when preference reversed', {k:len(v)==2 and all(v) for k,v in gate.items()})
