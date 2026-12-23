"""Evaluate fixed class axes without selecting examples by retrieval outcome."""
from .role_ztrace_report import p,d,sha,np,W,read as trace


def read():
    b=trace();f=np.load(d/'role_zblind.npz')
    for k in ['g','src','gpu','sk','ph','ck','cache','seed','rm']:
        np.testing.assert_array_equal(f[k],b[k])
    assert f['trace']==b['code'] and f['code']==sha(p.with_name('role_zblind.py'))
    assert f['ref']==sha(d/'role_ztrace.npz')
    rng=np.random.default_rng(42)
    src=f['src'];g=f['g'];ids=np.unique(src)
    parts=np.stack([rng.permutation(ids[g[ids]==k]) for k in range(25)]).reshape(25,2,50)
    np.testing.assert_array_equal(parts,f['ids'])
    n=(np.bincount(src)[parts]>1).sum((1,2))
    assert n.sum()==2499
    return f,n


def main():
    f,n=read()
    print(sha(d/'role_zblind.npz'),f['gpu'],n)
    v=f['sums'].sum(0)
    assert v.shape==(25,2,25,7) and np.isfinite(v).all()
    def ci(x):
        return '%.5f [%.5f,%.5f]'%(x[0],*np.quantile(x[1:],[.025,.975]))
    for i in range(2):
        z=(W@v[:,i].reshape(25,-1)).reshape(len(W),25,7)/100
        a,u,g,w,h=z.transpose(2,0,1)[:5]
        var=h*100/(W@n)[:,None]
        ratio=a/np.sqrt(np.maximum(var,1.e-15))
        print('prompt',i,'D win% G win% V sd D/sd')
        values=np.stack([a,u*100,g,w*100,var,np.sqrt(var),ratio],-1)
        for l in range(25):
            print(l,values[0,l].round(5) if l else values[0,l,:6].round(5))
        for l in [21,22,23,24]:
            print('step',l,*[ci(x) for x in (values[:,l]-values[:,l-1]).T])
        for j in range(2):
            t=f['sums'][j,:,i].sum(0)/1250
            print('fold',j,'win change',100*(t[23,1]-t[22,1]))


if __name__=='__main__':main()
