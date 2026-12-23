from .role_readspread_report import np,p,d,W,sha


def report():
    r=np.load(d/'native_support.npz');g=r['g'];y=g[r['s']];n=np.bincount(y)
    def ci(x):
        v=100*(W@np.bincount(y,weights=x))/(W@n)
        return np.round([v[0],*np.quantile(v[1:],[.025,.975])],5)
    for k in 'BN':
        tag='role_'+k.lower()+'photoblock';o=np.load(d/(tag+'.npz'));old=np.load(d/(tag.replace('block','level')+'.npz'))
        for a,b in [('code','role_bphotoblock'),('caller',tag),('src','role_b1inverse'),('pv','paired_rivals')]:assert o[a]==sha(p.with_name(b+'.py'))
        assert o['dev']==str(int(k=='N')) and o['ck']==r['ck'] and o['ev']==r['ev'] and o['ref']==sha(d/'native_support.npz')
        m=o['maps'];i=np.arange(len(g));u=o['top'];z=o['z']
        assert all(np.array_equal(h[h],i) for h in m) and (g[m[0]]==g).all() and (u[m[1]]==u).all()
        assert ((m!=i)==(old['maps'][0]!=i)).all() and np.array_equal(u,old['top'])
        assert np.array_equal(o['base'],r[k][:,:2])
        print(k,'changed class,top',(g[m]!=g).sum(1),(u[m]!=u).sum(1))
        for key in ['scores','neutral']:
            a=o[key].astype(float);b=old[key].astype(float)
            np.testing.assert_array_equal(a[0],b[0]);print(key,a.mean(1)*100)
            for lab,x in [('class',a[1]),('top',a[2]),('both',b[3]),('global',b[4])]:print(lab,'loss',ci(a[0,:,0]-x[:,0]))
            print('top-class',ci(a[2,:,0]-a[1,:,0]),'top-global',ci(a[2,:,0]-b[4,:,0]))
            print('interaction',ci((b[3]-a[1]-a[2]+b[4])[:,0]))


if __name__=='__main__':report()
