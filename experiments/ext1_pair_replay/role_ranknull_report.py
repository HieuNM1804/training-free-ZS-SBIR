"""Negative controls for held-out class preference on a shared gallery."""
from .role_recipient_report import d,p,sha,np

i,j=np.triu_indices(601,1)
def assess(X,P,allrows=True):
    delta=X[:,i]-X[:,j];other=delta.sum(0)-delta
    def ratio(D,R):
        return 100*(D*np.sign(R)).sum()/abs(D).sum()
    out=[ratio(delta,other)]
    if allrows:
        w=P[:,i]*P[:,j];a=delta*w
        out += [ratio(a,other),ratio(a,a.sum(0)-a)]
    return np.array(out)

def null(g):
    rng=np.random.default_rng(42);n=np.bincount(g);r=np.arange(1,len(g)+1)
    ap=[];prec=[]
    for it in range(601):
        y=rng.permutation(g);h=np.eye(25,dtype=np.int32)[y]
        a=np.bincount(y,weights=h.cumsum(0)[r-1,y]/r)/n
        if it==0:
            for c in range(25):
                m=y==c;assert abs(a[c]-(m.cumsum()[m]/r[m]).mean())<1e-12
        ap.append(a);prec.append(h[:100].sum(0))
    return np.array(ap).T,np.array(prec).T

def report():
    f=np.load(d/'role_b1atoms.npz');assert f['code']==sha(p.with_name('role_b1atoms.py'))
    assert f['ref']==sha(d/'native_support.npz');ap,prec=null(f['g'])
    print('uniform, posterior with equal reference, posterior with weighted reference')
    for k in [0,3]:
        X=f['atoms'][k].astype(float);P=f['masses'][k].astype(float);P/=P.sum(1,keepdims=True)
        print('B1' if k==0 else 'W0')
        for key,a in [('100',np.rint(100*X[:,:,1])),('200',np.rint(200*X[:,:,3])),('rand100',prec),('AP',X[:,:,0]),('randAP',ap)]:
            out=assess(a,P);print(key,out.round(5))
            if key.endswith('00'):assert np.all(a.sum(0)==a.sum(0)[0]) and np.allclose(out[:2],-100.)
        rng=np.random.default_rng(42)
        rows=[assess(rng.permuted(X[:,:,0],axis=1),P) for _ in range(50)]
        print('shuffle min median max',np.quantile(rows,[0,.5,1],axis=0).round(5))
if __name__=='__main__':report()
