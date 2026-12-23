"""Recompute the hierarchy and validate both matched panels against full matched scores."""
from .role_readspread_report import d,p,np,sha,W,ci


def read(suffix):
    module = 'role_rivalshift'+suffix
    path = d/(module+'.npz')
    f = np.load(path)
    old = np.load(d/('role_domainswap'+suffix+'.npz'))
    for key in ('mode','sk','ph','fs','re','rad','ck','g','src'):
        np.testing.assert_array_equal(f[key],old[key])
    for key,name in [('code',module),('body','role_rivalshift'),('swap','role_domainswap')]:
        assert f[key]==sha(p.with_name(name+'.py'))
    assert f['err'].max()<1.e-8 and f['stats'].shape==(2,5,25,4)
    assert f['gpu']=='Tesla T4' and f['panel'].shape==(2,5,25,25)
    np.testing.assert_array_equal(f['seed'],[42,43])
    np.testing.assert_allclose(f['a'],old['paired'],atol=1.e-10,rtol=0)
    cl = f['g'][np.unique(f['src'])]
    assert cl.shape==(2500,) and np.all(np.bincount(cl)==100)
    splits = f['splits']
    assert splits.shape==(5,2500) and (splits[0]==1).all()
    np.testing.assert_array_equal(splits[1::2]+splits[2::2],np.ones((2,2500)))
    for subset in splits[1:]:
        assert (np.bincount(cl,weights=subset)==50).all()
    table = f['panel']
    assert np.all(table>=0) and table.diagonal(axis1=2,axis2=3).max()==0
    np.testing.assert_allclose(1-table[:,0].sum(2),old['scores'][:2,:,0],atol=1.e-10,rtol=0)
    raw = table[1]-table[0]
    def center(z):
        return z-(1-np.eye(25))*z.sum(2,keepdims=True)/24
    arr = np.stack([center(raw),raw,center(table[0]),center(table[1]),center(table.sum(0))],1)
    a = f['stats']
    np.testing.assert_allclose(a[...,2],(arr[1::2]*arr[2::2]).sum(3),rtol=0,atol=1.e-11)
    np.testing.assert_allclose(a[...,3],(100*a[...,2]-a[...,1])/99,atol=1.e-11)
    np.testing.assert_allclose(a[:,0],2*(a[:,2]+a[:,3])-a[:,4],rtol=0,atol=1.e-11)
    e = f['single']
    assert e.shape==(5,25,4) and (np.diff(e[:,:,:3],axis=2)<=1.e-11).all()
    np.testing.assert_allclose(e[...,2],(arr[0]*arr[0]).sum(2),atol=1.e-11)
    print(f['mode'],sha(path),f['gpu'],'loss err',f['err'].max(),
          'A err',np.abs(f['a']-old['paired']).max())
    print('A SS SP',100*(1-table[:,0].sum(2).mean(1)))
    return a,splits


def ratios(x):
    k,t,c,u = x.T
    v = np.stack([c,t-c,k-t,u],1)
    np.testing.assert_allclose(v[:,:3].sum(1),k,atol=1.e-12)
    den = W@k
    assert np.all(den>0)
    out = 100*(W@v)/den[:,None]
    return np.column_stack([out[0],np.quantile(out[1:],[.025,.975],axis=0).T])


def show(a):
    for seed,row in zip([42,43],a):
        print(seed,'K,T,C,C-other x10000')
        for j,label in enumerate(['center shift','raw shift','SS','SP','sum']):
            print(label,np.round(row[j].mean(0)*1.e4,5))
            if j!=4:
                print('group/source/sketch shares',ratios(row[j])[:3,0].round(3))
        print('center shares and excluded-group mean with CI',ratios(row[0]).round(4))
        k,t,c,u = row[0].T*1.e4
        for label,x in [('K',k),('K-2T',k-2*t),('2C-K',2*c-k),('T-C',t-c),('C-other',u)]:
            ci(label,x)
        # Symmetrized cosine, comparing matched SP and SS across disjoint reference halves.
        den = (W@row[2,:,0])*(W@row[3,:,0])
        align = (W@(row[4,:,0]-row[0,:,0]))/(4*np.sqrt(den))
        print('SS vs SP',np.round([align[0],*np.quantile(align[1:],[.025,.975])],6))


def main():
    a,s = read('')
    b,r = read('_fixed')
    np.testing.assert_array_equal(s,r)
    for name,x in [('R',a),('fixed',b)]:
        print(name)
        show(x)
    for j in [0,1]:
        ci('K R-fixed x10000',(a[j,0,:,0]-b[j,0,:,0])*1.e4)


if __name__=='__main__':
    main()
