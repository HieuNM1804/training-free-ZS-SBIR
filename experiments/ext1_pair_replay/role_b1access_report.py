"""Log-rank regret, not a search for a value of k. Source and class aggregates."""
from .role_readspread_report import d,p,sha,np,W


def pair(name,values,weights):
    sampled = 100*(W@values)/(W@weights)[:,None]
    print(name,' '.join('%.4f [%.4f,%.4f]'%(v[0],*np.quantile(v[1:],[.025,.975])) for v in sampled.T),
          'positive',(values>0).sum(0))


def main():
    path = d/'role_b1access.npz'
    f = np.load(path)
    assert f['code']==sha(p.with_name('role_b1access.py'))
    a = np.load(d/'role_b1atoms.npz')
    for key in ('src','g','ref','pv','inv','nt','gpu','cache','ck'):
        np.testing.assert_array_equal(f[key],a[key])
    assert list(f['names'])==['role_b1atoms','role_b1shape','role_b1interfere_ctrl']
    for name,digest in zip(f['names'],f['inputs']):
        assert sha(d/(name+'.npz'))==digest
    print(sha(path),f['gpu'])
    y = a['g'][a['src']]
    n = np.bincount(y)
    ns = np.bincount(a['g'][np.unique(a['src'])])
    assert ns.shape==(25,) and np.all(ns==100)
    v = f['sums']
    r = f['ranks']
    assert v.shape==(6,2,25,601,2) and r.shape==(6,14179,2,2)
    assert np.all((r>=1)&(r<=602)) and np.all(r[:,:,:,1]<=601)
    assert (np.diff(v,axis=3)>-1.e-6).all()
    assert list(f['tags'])==['B1 sketch','B1 photo','W sketch D','W sketch F','W photo D','W photo F']
    for i,j in enumerate([0,0,3,3,3,3]):
        U = a['atoms'][j].max(1)[:,[0,2]]
        for k,num in enumerate((n,ns)):
            np.testing.assert_allclose(v[i,k,:,-1],U*num[:,None],atol=1.e-6,rtol=0)
        if i in (0,2):
            h = np.einsum('cw,cwk->ck',a['counts'][j],a['atoms'][j][:,:,[0,2]])
            np.testing.assert_allclose(v[i,0,:,0],h,atol=2.e-3,rtol=0)
    ks = 2**np.arange(10)
    weights = np.diff(np.log(np.arange(1,602)))/np.log(601)
    gap = v[:,:,:,-1:]-v
    area = np.einsum('inckd,k->incd',gap[:,:,:,:-1],weights)
    print('oracle along log rank',ks,'and end')
    for j,tag in enumerate(f['tags']):
        print(tag)
        mean = v[j,0].sum(0)/len(y)
        for k in range(2):
            print('all' if k==0 else '200',(100*mean[np.r_[ks-1,600],k]).round(3))
            z = r[j,:,k,:]
            print('median rank reach D, U',np.median(z,axis=0),'never D',int((z[:,0]==602).sum()),
                  'pct reach D at 1 2 4 8 16',np.round(100*(z[:,[0]]<=ks[:5]).mean(0),3))
        print('log regret by query',(area[j,0].sum(0)*100/len(y)).round(5))
    for k,num in enumerate((n,ns)):
        print('weight','query' if k==0 else 'source','reductions @all and @200')
        bq,bg,qd,qf,gd,gf = area[:,k]
        img = (qd+qf-gd-gf)/2
        prompt = (qd+gd-qf-gf)/2
        for tag,x in [('B1 image',bq-bg),('W image',img),('D to F',prompt),
                      ('image minus prompt',img-prompt),('image plus prompt',img+prompt),
                      ('swap contrast',qf+gd-qd-gf)]:
            pair(tag,x,num)
        np.testing.assert_allclose(img+prompt,qd-gf,rtol=0,atol=1.e-8)


if __name__=='__main__':
    main()
