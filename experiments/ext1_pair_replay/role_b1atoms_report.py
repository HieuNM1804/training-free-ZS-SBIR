"""The exact expected performance of a single random name vs a mixed query."""
from .role_b1spectrum_report import d,p,sha,np,read,decompose,effect


def split(u):
    a,b = decompose(u.reshape(2,2,2,2,25,4))
    return u[3,3]-u[0,0],b[0,1],a[3]


def main():
    f = np.load(d/'role_b1atoms.npz')
    ref = np.load(d/'role_b1spectrum.npz')
    assert f['sp']==ref['body'] and f['code']==sha(p.with_name('role_b1atoms.py'))
    for k in ('src','g','ck','cache','nt','pv','inv','ref','evaluator','gpu'):
        np.testing.assert_array_equal(f[k],ref[k])
    assert f['errors'].max()<1.e-6
    print(sha(d/'role_b1atoms.npz'),f['gpu'],f['errors'].max(),'reference',f['reference'])
    a,_,n = read('role_b1spectrum',0)
    b,_,r = read('role_b1spectrum_w',1)
    np.testing.assert_array_equal(n,r)
    D = np.concatenate([a,b],1)[:,:,:,:4]
    masses,hard,atoms = (f[k].astype(float) for k in ('masses','counts','atoms'))
    assert atoms.shape==(4,25,601,4) and ((atoms>=0)&(atoms<=1+1.e-6)).all()
    for v in (masses,hard):
        assert v.shape==(4,25,601) and (v>=0).all()
        np.testing.assert_allclose(v.sum(-1),np.tile(n,(4,1)),rtol=0,atol=1.e-6)
    E,H = (np.einsum('icw,jcwk->ijck',z,atoms) for z in (masses,hard))
    U = atoms.max(2)*n[None,:,None]
    assert np.max(E-U)<1.e-6 and np.max(H-U)<1.e-6
    np.testing.assert_allclose(D,U-(U-E)+(D-E),rtol=0,atol=1.e-7)
    print('mAP P100 mAP200 P200 for all endpoints')
    for i,j in [(0,0),(0,3),(3,0),(3,3)]:
        print('sketch',i,'photo',j)
        for key,x in [('D',D[i,j]),('U',U[j]),('H',H[i,j]),('E',E[i,j])]:
            print(key,(100*x.sum(0)/n.sum()).round(5))
        effect('D-H',D[i,j]-H[i,j],n)
        effect('D-U',D[i,j]-U[j],n)
        effect('D-E',D[i,j]-E[i,j],n)
    print('contrasts mAP P100 mAP200 P200')
    for name,x,y,z in zip(['W0-B1','sketch order x photo levels','photo levels'],split(D),split(E),split(H)):
        print(name)
        effect('D',x,n)
        for tag,w in [('E',y),('H',z)]:
            effect(tag,w,n)
            effect('D-'+tag,x-w,n)
            effect('twice '+tag+' minus D',2*w-x,n)
    effect('change in U',U[3]-U[0],n)
    effect('change in gap U-H',U[3]-U[0]-H[3,3]+H[0,0],n)


if __name__=='__main__':
    main()
