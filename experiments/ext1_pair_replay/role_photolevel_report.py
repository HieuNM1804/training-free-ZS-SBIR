from .role_readspread_report import np,p,d,W,sha


def report():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']]
    def ci(x):
        v=100*(W@np.bincount(y,weights=x))/(W@np.bincount(y))
        return np.round([v[0],*np.quantile(v[1:],[.025,.975])],5)
    for k in 'BN':
        tag='role_'+k.lower()+'photolevel';o=np.load(d/(tag+'.npz'))
        for a,b in [('code','role_bphotolevel'),('caller',tag),('src','role_b1inverse'),('pv','paired_rivals')]:assert o[a]==sha(p.with_name(b+'.py'))
        assert o['dev']==str(int(k=='N')) and o['ck']==r['ck'] and o['ev']==r['ev'] and o['ref']==sha(d/'native_support.npz')
        m=o['maps'];i=np.arange(len(g));u=o['top'];z=o['z']
        assert all(np.array_equal(h[h],i) for h in m) and (g[m[:2]]==g).all() and (u[m[:2]]==u).all()
        assert ((m!=i)==(m[0]!=i)).all()
        err=abs(o['base']-r[k][:,:2]);assert err.mean(0).max()<1e-6
        print(k,o['gpu'],sum(m[0]!=i),'mean confidence difference',np.abs(z[m]-z).mean(1),'check',o['checks'],'err',err.max(0))
        for key in ['scores','neutral']:
            a=o[key].astype(float);assert np.isfinite(a).all() and a.shape==(5,14179,2)
            print(key,'AP P100',np.round(a.mean(1)*100,5))
            if key=='neutral':np.testing.assert_allclose(a[0],a[1],rtol=0,atol=1e-10)
            else:print('baseline - reconstructed',ci(o['base'][:,0]-a[0,:,0]))
            for j in (1,2,3,4):print('loss',j,*[ci(v) for v in (a[0]-a[j]).T])
            print('extra',ci(a[3,:,0]-a[2,:,0]))


if __name__=='__main__':report()
