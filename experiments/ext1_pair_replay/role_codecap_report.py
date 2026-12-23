"""Offline ranking bounds for sketch codes on Ext-1. Labels used only post hoc."""
from itertools import permutations
from .role_leader_report import d,p,sha,np,r,y,ci

def block(n,h):
    before=n.cumsum()-n
    return n-before*(h[before+n]-h[before])

def bounds(c,n,h):
    # c is query multiplicity, n is gallery multiplicity per relevant class.
    a=np.flatnonzero(c);n=n[a];c=c[a];w=c/n
    o=np.argsort(-w,kind='stable');w=w[o];n=n[o]
    lo=max(block(n[j],h)@w[j] for j in [np.arange(len(w)),np.argsort(-c[o],kind='stable')])
    upper=[]
    for i in range(1,len(n)+1):upper.append(block(np.sort(n[:i])[::-1],h).sum())
    hi=min(float(c.sum()),np.dot(w-np.r_[w[1:],0],upper))
    assert lo<=hi+1e-8
    return lo,hi

def check():
    rng=np.random.default_rng(42);cnt=0
    for n in [[1,2,3],[2,2,2],[1,3,4],[1,2,2,2],[1,1,1]]:
        N=np.array(n);h=np.r_[0.,np.cumsum(1/np.arange(1,sum(n)+1))]
        S=np.array(list(set(permutations(np.repeat(np.arange(len(n)),n)))))
        x=(S[:,:,None]==np.arange(len(n)));v=(x*x.cumsum(1)/np.arange(1,sum(n)+1)[None,:,None]).sum(1)/N
        for c in rng.integers(1,20,size=(50,len(n))):
            lo,hi=bounds(c,N,h);best=(v@c).max();assert lo-1e-8<=best<=hi+1e-8
            if N.max()==N.min():assert hi-lo<1e-8
            cnt+=1
    print('exhaustive checks',cnt)

def count(k,src):
    return np.bincount(k).astype(float)[k]-np.unique(np.c_[k,src],axis=0,return_inverse=True,return_counts=True)[2][np.unique(np.c_[k,src],axis=0,return_inverse=True)[1].reshape(-1)]

def report():
    check();src=r['s'];n=np.bincount(r['g']);h=np.r_[0.,np.cumsum(1/np.arange(1,n.sum()+1))]
    for k in 'bn':
        f=d/f'role_{k}signmap.npz';a=np.load(f);idx=a['idx'];g=idx[:,0];assert np.array_equal(g,np.load(d/f'role_{k}noun.npz')['idx'])
        assert a['ref']==sha(d/'native_support.npz') and a['code']==sha(p.with_name('role_bsignmap.py'))
        head=np.load(d/f'role_{k}axis.npz')['data'][:,4].astype(float);assert (a['gap']>0).all()
        print(k,sha(f),'head',round(100*head.mean(),5))
        for i in (1,2):
            z=np.unique(idx[:,:i],axis=0,return_inverse=True)[1].reshape(-1)
            c=np.bincount(25*z+y,minlength=25*(z.max()+1)).reshape(-1,25)
            lo,hi=100*np.sum([bounds(row,n,h) for row in c],axis=0)/len(y)
            print('id',i,len(c),'singletons',(c.sum(1)==1).sum(),'bounds',round(lo,6),round(hi,6),'unavoidable',round(100-hi,6),round(100-lo,6),'avoidable',round(lo-100*head.mean(),6),round(hi-100*head.mean(),6))
            total=count(z,src);diff=np.bincount(z)[z]-c[z,y];assert (diff<=total).all()
            print('distinct source pairs',int(total.sum()/2),'diff pct',round(100*diff.sum()/total.sum(),5))
            if i==1:t0,x0=total,diff
        same=np.bincount(g)[g];prob=np.divide(np.bincount(z)[z]-1,same-1,out=np.zeros(len(g)),where=same>1)
        print('shuffled expected counts ratio pct',round(100*(prob@x0)/(prob@t0),5))
if __name__=='__main__':report()
