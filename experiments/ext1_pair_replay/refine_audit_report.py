"""Check the transfer of B1 and the image-dependent scalar in the new feature."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_audit-plan.md')=='388cb6f7a3aed238b233e8339891f8f0c62aa32d109b253a3a8df7a52a1fb2f2'
r=np.load(d/'native_support.npz')
a=np.load(d/'refine_audit.npz');b=np.load(d/'refine_baseline.npz')
for k,f in [('refine_audit',a),('refine_baseline',b)]:
    assert f['code']==sha(p.with_name(k+'.py')) and f['ref']==sha(d/'native_support.npz')
    assert f['ev']==r['ev'] and f['rm']==sha(p.with_name('refine_measure.py'))
    print(k,f['gpu'],f['code'],sha(d/(k+'.npz')))
assert a['nt']==sha(p.with_name('native_ties.py')) and b['pv']==r['b1'] and b['err']<1e-6
np.testing.assert_allclose(b['b'],r['B'][:,:2],atol=1.e-6,rtol=0)
np.testing.assert_allclose(a['candidate'][:,:4],np.load(d/'refine_measure.npz')['x'],atol=1.e-6,rtol=0)
np.testing.assert_allclose(a['W'][:,:2],r['W'][:,:2],atol=1.e-6,rtol=0)
g=r['g'];s=r['s'];y=g[s]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,z,m=y>=0,weights=np.ones(len(y))):
    t=np.bincount(y[m],(weights*z)[m],minlength=25);n=np.bincount(y[m],weights[m],minlength=25)
    num=boot@t;den=boot@n;sel=den>0
    val=100*t.sum()/n.sum();lo,hi=np.quantile(100*num[sel]/den[sel],[.025,.975])
    print(key,'%.5f [%.5f, %.5f] %d/%d'%(val,lo,hi,sum(t>0),sum(n>0)))
    return val,lo
x=a['candidate'];w=a['W']
for k in ('b','top','full'):
    assert b[k].shape==(14179,2)
    print('B1 '+k,100*b[k].astype(float).mean(0))
    stat('candidate - '+k,x[:,0]-b[k][:,0])
def rate(z):
    return (z[:,4]+.5*z[:,5])/99
def counts(l,i,n):
    return np.bincount(n*l+i,minlength=25*n).reshape(25,n)
def modes(k,n):
    u=counts(y,a[k+'qt'],n);v=counts(g,a[k+'gt'],n)
    both=(u*v).sum();pos=u.sum(1)@v.sum(1)
    other=(u.sum(0)@v.sum(0))-both
    print(k,'equal max on positive / negative, percent',round(100*both/pos,6),round(100*other/(len(y)*len(g)-pos),6))
    ids=a[k+'qt'];same=v[y,ids];n=v.sum(1)[y]
    print(k,'query-weighted equal max on positive / negative, percent',round(100*(same/n).mean(),6),round(100*((v.sum(0)[ids]-same)/(len(g)-n)).mean(),6))
    return (u.argmax(1)==v.argmax(1))[y]
weights=1/np.bincount(s)[s]
for k in ('candidate','W','root','random'):
    z=a[k]
    assert z.shape==(14179,6) and np.isfinite(z).all()
    assert (z[:,0]+4e-7>=z[:,2]).all() and (z[:,0]-4e-7<=z[:,3]).all()
    assert z.min()>=0 and z[:,:4].max()<=1.000001 and z[:,4:].sum(1).max()<=99
    print(k,'mAP P100 low high',np.round(100*z[:,:4].mean(0),6))
    print(k,'source win / ties',round(100*np.average(rate(z),weights=weights),5),round(100*np.average(z[:,5]/99,weights=weights),5))
    m=modes(k,601 if k=='W' else 33121)
    if k=='W':match=m
    if k!='candidate':
        stat('minus '+k,x[:,0]-z[:,0])
        stat('worst minus '+k,x[:,2]-z[:,3])
        stat('source minus '+k,rate(x)-rate(z),weights=weights)
assert match.sum()==9681
for mask in (match,~match):
    print('group',mask.sum())
    stat('source vs W',rate(x)-rate(w),mask,weights)
    stat('AP vs root',x[:,0]-a['root'][:,0],mask)
    stat('AP vs random',x[:,0]-a['random'][:,0],mask)
print('top1 argmax changes root vs candidate q/g',*[np.sum(a['root'+t]!=a['candidate'+t]) for t in ('qt','gt')])
