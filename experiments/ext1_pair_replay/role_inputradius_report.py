"""Validate each spread identity and compare matched source averages."""
import numpy as np
from .role_bindingdepth_report import p, d, sha, ci


def main():
    path = d/'role_inputradius.npz'
    f = np.load(path)
    b = np.load(d/'role_bindingdepth.npz')
    for k,v in [('code','role_inputradius'),('bd','role_bindingdepth'),('wb','role_writebind')]:
        assert f[k] == sha(p.with_name(v+'.py'))
    a = f['a']
    assert f['ck']==b['ck'] and f['e'].max()<1.e-8
    assert a.shape==(3,25,22) and np.isfinite(a).all() and a[:,:,11].min()>0
    np.testing.assert_allclose(a[:,:,0], b['raw'][:,:,3],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(a[:,:,20],b['a'][:,:,0,3]/2,atol=1.e-9,rtol=0)
    np.testing.assert_allclose(a[:,:,1],a[:,:,3]+a[:,:,4],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(a[:,:,4],a[:,:,5]+a[:,:,6],atol=1.e-9,rtol=0)
    np.testing.assert_allclose(a[:,:,7]+a[:,:,8],1.,atol=1.e-9,rtol=0)
    print(f['gpu'],sha(path),'errors',f['e'])
    print('sketch, source, gallery')
    keys = ['input','centered','normalized','radius','direction','mean radius term',
            'coupled','fraction radial','fraction direction','unit','mean radius','min radius',
            'after pre gain','ln1 standardized','ln1 output']
    for j, k in enumerate(keys):
        print(k,np.round(a[:,:,j].mean(1),6))
    diff = a[1]-a[0]
    for j,key in enumerate(['input','centered','pre norm','pre gain','ln1 norm','ln1 gain','epsilon']):
        ci('delta log '+key,diff[:,15+j])
    ci('delta log change from normalizing',diff[:,17]-diff[:,16])
    for j,k in enumerate(keys[3:10]):
        ci('source - sketch '+k,diff[:,3+j])
    ci('fraction radial of mean difference', diff[:,3]/diff[:,1])
    print('radial part of mean spread gap',diff[:,3].mean()/diff[:,1].mean())


if __name__ == '__main__':
    main()
