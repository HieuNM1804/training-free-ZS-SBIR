"""Two-sided loss among photos with matched lexical occupancy and leading IDs."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_ambiguity-plan.md')=='862aa06090b502041abdb35d7ff9be2762a105be80afc0d7b6af39e385ae2943'
f=np.load(d/'refine_ambiguity.npz');r=np.load(d/'native_support.npz')
assert f['rm']==sha(p.with_name('refine_measure.py')) and f['nt']==sha(p.with_name('native_ties.py'))
assert f['code']==sha(p.with_name('refine_ambiguity.py')) and f['ref']==sha(d/'native_support.npz')
assert f['ev']==r['ev'] and f['err']<1.e-10 and f['share']<1.00001
a=np.load(d/'refine_audit.npz');c=np.load(d/'refine_recurrence.npz')
g=r['g'].astype(int);y=g[r['s']];m=np.bincount(g);n=np.bincount(y)
l=f['loss'];H=np.load(d/'refine_scale.npz')['H'].astype(float)
assert np.isfinite(l).all() and l.shape==(2,4,17100) and l.min()>-1.e-12
print(f['gpu'],f['code'],sha(d/'refine_ambiguity.npz'),'max accounting error',f['err'])
for k,key in enumerate(('candidate','root')):
    expected=1-f['ap'][k].mean()
    np.testing.assert_allclose(f['ap'][k],a[key][:,0],atol=4.e-7,rtol=0)
    np.testing.assert_allclose(l[k,:2].sum(1),expected*len(y),atol=1.e-8,rtol=0)
    print(key,'loss, part on O for P, N, share percent',round(100*expected,6),
          np.round(100*l[k,2:].sum(1)/len(y),6),np.round(100*l[k,2:].sum(1)/l[k,:2].sum(1),4))

def pairs():
    group=(g.astype(np.int64)*601+r['Wgt'])*32875+r['Ngt']
    perm=np.random.default_rng(42).permutation(len(g))
    order=perm[np.lexsort((H[perm],group[perm]))]
    out=[]
    for ix in np.split(order,np.flatnonzero(np.diff(group[order]))+1):
        size=len(ix)//2
        if not size:continue
        for offset in range(1+len(ix)%2):
            u=ix[offset:offset+size*2].reshape(-1,2)
            out.append(np.c_[u,np.full(size,1/(1+len(ix)%2))])
    i,j,w=np.concatenate(out).T
    i=i.astype(int);j=j.astype(int)
    assert (g[i]==g[j]).all() and (r['Wgt'][i]==r['Wgt'][j]).all() and (r['Ngt'][i]==r['Ngt'][j]).all()
    return i,j,w
i,j,wt=pairs()
B=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def measure(mask):
    u=i[mask];v=j[mask];w=wt[mask]
    x=r['Wge'].astype(float);t=np.sign(x[u]-x[v])
    g1=g[u];wc=np.bincount(g1,w,minlength=25);den=B@wc;sel=den>0
    print('rows, weighted pairs, classes',len(u),w.sum(),(wc>0).sum())
    def show(k,z):
        val=np.bincount(g1,w*z,minlength=25)
        lo,hi=np.quantile((B[sel]@val)/den[sel],[.025,.975])
        print('%s %+.6f [%.6f, %.6f] %d/%d'%(k,val.sum()/wc.sum(),lo,hi,sum(val>0),sum(wc>0)))
        return lo>0
    show('abs H gap',abs(H[u]-H[v]))
    show('abs top gap',abs(f['top'][u]-f['top'][v]))
    show('entropy gap',abs(x[u]-x[v]))
    for k,name in enumerate(('z','h')):
        neg=c['count'][:,:,1-k].astype(float)/(n*m)[:,None]
        q=t*(neg[:,u]-neg[:,v])
        win=(np.sign(q).sum(0)/24+1)/2
        show(name+' other query class wins percent',100*win)
        show(name+' pair inversion gap pp',100*q.sum(0)/24)
        pos=show(name+' positive loss per 100 photos',1e4*t*(l[k,0,u]-l[k,0,v])/len(y))
        bad=show(name+' negative loss per 100 photos',1e4*t*(l[k,1,u]-l[k,1,v])/len(y))
        print('both cost gaps positive',pos and bad)
        for ell in (2,3):
            show(name+' O contribution '+('P' if ell==2 else 'N'),1e4*t*(l[k,ell,u]-l[k,ell,v])/len(y))
mask=abs(H[i]-H[j])<.01
print('prespecified H gap <.01');measure(mask)
print('no H threshold');measure(wt>0)
print('post hoc H and top gaps <.01');measure(mask&(abs(f['top'][i]-f['top'][j])<.01))
