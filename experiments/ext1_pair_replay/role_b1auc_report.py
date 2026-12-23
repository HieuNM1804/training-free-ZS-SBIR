"""Dyadic class bootstrap for pair separation independent of a shared offset."""
from .role_readspread_report import d,p,sha,np,W


def contrasts(name,mat):
    i,j = np.triu_indices(25,1)
    weights = W[:,i]*W[:,j]
    weights /= weights.sum(1,keepdims=True)
    assert np.isfinite(weights).all()
    val = 100*(weights@mat[i,j].reshape(len(i),-1))
    print(name,' '.join('%.5f [%.5f,%.5f]'%(v[0],*np.quantile(v[1:],[.025,.975])) for v in val.T))


def main():
    path = d/'role_b1auc.npz'
    f = np.load(path)
    ref = np.load(d/'role_b1paired.npz')
    for k in ('src','g','ck','nt','pv','inv','rs','gpu','cache','halves','ref'):
        np.testing.assert_array_equal(f[k],ref[k])
    assert f['source']==ref['body'] and f['code']==sha(p.with_name('role_b1auc.py'))
    for k,role in enumerate(['','_photo']):
        a = np.load(d/('role_b1trace'+role+'.npz'))
        assert f['states'][k]==a['states'] and f['wb']==a['wb']
    data = f['tables'].reshape(2,2,2,2,4,25,25,2)
    assert np.isfinite(data).all() and data.min()>-1.e-8 and data.max()<1+1.e-8
    np.testing.assert_allclose(data,data.swapaxes(-2,-3),rtol=0,atol=1.e-9)
    np.testing.assert_allclose(data.diagonal(axis1=-2,axis2=-3),.5,rtol=0,atol=1.e-9)
    print(f['gpu'],sha(path),'redundant names',f['duplicates'])
    stages = ('11A','11M','12A','12M')
    for seed,folds in enumerate(data,42):
        for method,domains in zip(['B1','W'],folds.mean(0)):
            print(seed,method,'pair accuracy & AUC')
            for label,block in zip(['sketch','photo'],domains):
                print(label)
                for stage,x in zip(stages,block):
                    contrasts(stage,x)
                delta = block[1]-block[0]
                contrasts('11M-11A',delta)
                contrasts('AUC change minus accuracy change',delta[:,:,1]-delta[:,:,0])
                contrasts('12M-11M',block[3]-block[1])
            print('photo minus sketch')
            for stage,x in zip(stages,domains[1]-domains[0]):
                contrasts(stage,x)


if __name__=='__main__':
    main()
