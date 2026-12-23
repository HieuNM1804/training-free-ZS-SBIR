"""Class-excluded recurrence. No class-conditioned statistic used at inference."""
from pathlib import Path
from hashlib import sha256
import numpy as np
from scipy.stats import rankdata
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_recurrence-plan.md')=='6739e977ccdfa5a2e844bbbd1b4afdaae3a2468bf12143ec006b2aa2e5cf2ac5'
f=np.load(d/'refine_recurrence.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('refine_recurrence.py')) and f['ref']==sha(d/'native_support.npz')
raw=np.load(d/'radial_crossing.npz');sc=np.load(d/'refine_scale.npz')
g=r['g'];y=g[r['s']];n=np.bincount(y);m=np.bincount(g);N=len(y);idx=np.arange(25)
np.testing.assert_array_equal(raw['y'],y);np.testing.assert_array_equal(raw['g'],g)
x=np.load(d/'refine_side.npz')['x']
neg=(x[:,:,2]-x[:,:,0]+x[:,:,3]-x[:,:,1]).mean(1)/2
np.testing.assert_allclose(f['N'],neg,atol=1.e-11,rtol=0)
effect=f['effect'].astype(float)
np.testing.assert_allclose(effect.sum(1),np.bincount(y,neg),atol=1e-5,rtol=0)
assert f['err']<1.e-10 and f['wrong']<1.e-11
count=f['count'].astype(float)
assert not count[g,np.arange(len(g))].any()
assert not effect[g,np.arange(len(g))].any()
assert count.min()>=0 and (count<=n[:,None,None]*m[:,None,None]).all()
print(f['gpu'],f['code'],sha(d/'refine_recurrence.npz'),'max error',f['err'])
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(k,x):
    t=x.sum(1) if x.ndim==2 else x
    l,h=np.quantile(100*(boot@t)/(boot@n),[.025,.975])
    print('%s %+.6f [%.6f, %.6f] %d/25'%(k,100*t.sum()/N,l,h,sum(t>0)))
    return l>0
def top_half(v):
    t=np.median(v,axis=1,keepdims=True)
    eq=(v==t);z=(v>t).astype(float);k=z.shape[1]
    weight=(k*.5-z.sum(1,keepdims=True))/eq.sum(1,keepdims=True).clip(min=1)
    out=z+weight*eq
    assert out.min()>=0 and out.max()<=1
    np.testing.assert_allclose(out.sum(1),k*.5,atol=1e-7)
    return out
def outside(values):
    q=np.zeros_like(effect);rho=np.zeros(25)
    for j in idx:
        cols=np.where(g==j)[0];L=len(cols)
        u=rankdata(values[:,cols],axis=1,method='average')/L
        row=idx[idx!=j]
        rest=np.stack([row[row!=k] for k in row])
        med=np.median(u[rest],axis=1)
        q[np.ix_(row,cols)]=top_half(med)
        z=rankdata(np.median(u[row],axis=0))
        rho[j]=np.corrcoef(z,rankdata(sc['H'][cols]))[0,1]
    return q,rho
show('N',effect);show('gross up',np.maximum(effect,0));show('gross down',np.minimum(effect,0))
# Quantize F to exact integer counts before ranking, avoiding floating ties.
fixed=np.rint(raw['x'][:,:,2]*m[:,None])
assert abs(fixed-raw['x'][:,:,2]*m[:,None]).max()<1e-5
dW={}
for name,A in [('h',count[:,:,0]),('fixed',fixed),('z',count[:,:,1])]:
    w,rho=outside(A);dW[name]=w
    print(name,'H Spearman mean median min max number positive',np.round([rho.mean(),np.median(rho),rho.min(),rho.max()],5),sum(rho>0))
    show(name+' high',w*effect);show(name+' low',(1-w)*effect)
    print('dominant',show(name+' difference',(2*w-1)*effect))
    show(name+' high gross up',w*np.maximum(effect,0));show(name+' high gross down',w*np.minimum(effect,0))
    # Count baselines and changes in inversion rates within the two strata.
    for label,b in [('high',w),('low',(1-w)*(g!=idx[:,None]))]:
        total=(b*count[:,:,0]).sum(1)
        delta=(b*(count[:,:,0]-count[:,:,1])).sum(1)
        print(name,label,'base rate / relative net reduction',np.round([100*total.sum()/(n*m*(len(g)-m)*.5).sum(),100*delta.sum()/total.sum()],6))
common=dW['h']*dW['fixed']
print('overlap share in each high half',round(2*common.sum()/(24*len(g)),6))
for i,u in enumerate((dW['h'],1-dW['h'])):
    for j,v in enumerate((dW['fixed'],1-dW['fixed'])):
        show('h/fixed '+str(i)+str(j),u*v*effect)
print('recurrence groups fixed throughout bootstrap')
