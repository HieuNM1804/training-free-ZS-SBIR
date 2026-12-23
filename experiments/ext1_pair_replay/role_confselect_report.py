from .role_readspread_report import np,p,d,W,sha
from .role_tailword_report import data,summary


def opt(x,z):
    # Rows sorted by z, indivisible equal values. At most four intervals.
    i=np.argsort(z,kind='stable');start=np.r_[0,1+np.flatnonzero(np.diff(z[i]))]
    u=np.add.reduceat(x[i],start,axis=0)
    c=np.vstack((np.zeros(x.shape[1]),u.cumsum(0)))
    f=c.max(1)
    for _ in range(3):
        f=(c+np.maximum.accumulate(f[:,None]-c,axis=0)).max(1)
    return f[-1]


def check():
    import itertools
    rng=np.random.default_rng(42)
    for n in range(1,9):
        for rep in range(6):
            z=rng.integers(0,n,n) if rep%2 else rng.permutation(n)
            x=np.column_stack([np.zeros(n),rng.normal(size=(n,2))]);j=z.argsort();v=0
            cuts=1+np.flatnonzero(np.diff(z[j]))
            for count in range(min(3,len(cuts))+1):
                for seq in itertools.combinations(cuts,count):
                    v=max(v,sum(x[part].sum(0).max() for part in np.split(j,seq)))
            assert abs(v-opt(x,z))<1e-9


def report():
    check();print('48 direct checks OK')
    for k in 'BN':
        y,_,q,ids,_,_=data(k,True);stem='role_'+k.lower()
        r=np.load(d/(stem+'tailword.npz'));a=np.load(d/(stem+'posttwo.npz'))
        assert r['ref']==a['ref']==sha(d/'native_support.npz')
        A=r['ap'];I=r['idx'];P=r['prob'];L=r['logit'];assert np.array_equal(I[:,:2],a['idx'])
        i,j=np.nonzero(I==ids[y,None]);m=(j>=10)&(j<32);i=i[m];j=j[m];n=len(y)
        z=np.zeros(n);z[i]=(A[i,j]+A[i,j+2])/2-A[i,j+1]
        print(k,len(i));summary(y,'weighted',z);summary(y,'best-one-drop',A.max(1)-A[:,0])
        summary(y,'drop-one-weak',np.maximum(A[:,11:33].max(1)-A[:,0],0.))
        print('worst equals label among eligible',np.mean(A[i,11:33].argmin(1)==j-10))
        H=a['data'][:,:3,0].astype(float);x=H-H[:,:1];out=[]
        for label,t in [('gap',L[:,0]-L[:,1]),('top',P[:,0]),('two',P[:,:2].sum(1))]:
            val=opt(x,t);c=np.array([opt(x[y==u],t[y==u]) for u in range(25)])
            assert -1e-9<=val<=c.sum()+1e-9
            print(label,'global',100*val/n,'separate',100*c.sum()/n);out.append(c)
        c=np.max(out,axis=0);v=100*(W@c)/(W@np.bincount(y));print('upper',v[0],np.quantile(v[1:],[.025,.975]))


if __name__=='__main__':report()
