"""Check exact crossed effects on disjoint panels, including symmetric rival changes."""
from .role_readspread_report import d,p,sha,np,ci,W
from .role_rivalbias_report import split


def read(name,role):
    path = d/(name+'.npz')
    f = np.load(path)
    ref = np.load(d/'role_rivalorder_z.npz')
    for k in ('g','src','gpu','splits','rs','ck','rm','nt'):
        np.testing.assert_array_equal(f[k],ref[k])
    assert f['code']==sha(p.with_name(name+'.py'))
    assert f['body']==sha(p.with_name('role_semanticcross.py'))
    assert f['cache']==ref['keys'][0] and f['err'].max()<1.e-8
    a,x = f['panel'],f['stats']
    assert a.shape==(4,4,25,25) and x.shape==(2,7,25,4) and f['role']==role
    assert np.isfinite(x).all() and (a>=0).all() and a.sum(3).max()<=1+1.e-9
    np.testing.assert_array_equal(a.diagonal(axis1=2,axis2=3),0)
    if role==0:
        np.testing.assert_allclose(a[[0,3]],ref['panel'],atol=1.e-11,rtol=0)
    sd,sf,pd,pf = a-a.sum(3,keepdims=True)*(1-np.eye(25))/24
    v = (pd+pf-sd-sf)/2
    h = (sf+pf-sd-pd)/2
    terms = np.stack([v,h,v+h,v-h,pf-pd-sf+sd,pd-sd,pf-sf],1)
    np.testing.assert_allclose((terms[::2]*terms[1::2]).sum(3),x[...,2],rtol=0,atol=1.e-11)
    np.testing.assert_allclose(x[:,2]+x[:,3],2*(x[:,0]+x[:,1]),rtol=0,atol=1.e-11)
    np.testing.assert_allclose((100*x[...,2]-x[...,1])/99,x[...,3],rtol=0,atol=1.e-11)
    print('query',role,f['gpu'],sha(path),'error',f['err'].max())
    return 100*(1-a.sum(-1)),1.e4*x,terms


def show(acc,x,terms):
    for i in range(2):
        print(42+i,'A SD SF PD PF')
        sd,sf,pd,pf = acc[:,2*i:2*i+2].mean(1)
        print(np.array([sd,sf,pd,pf]).mean(1).round(6))
        ci('matched minus mismatched',(sd+pf-sf-pd)/2)
        ci('D-F on S',sd-sf)
        ci('F-D on P',pf-pd)
        ci('PF-SD',pf-sd)
        ci('PD-SD',pd-sd)
        ci('PF-SF',pf-sf)
        print('K x10000 V T matched swapped interaction D F')
        for j,label in [(0,'all'),(2,'class')]:
            v,h,plus,minus,*_ = x[i,:,:,j]
            print(label,x[i,:,:,j].mean(1).round(5))
            ci(label+' matched minus swapped',plus-minus)
            ci(label+' matched minus V',plus-v)
            ci(label+' T minus V',h-v)
        pair = terms[2*i:2*i+2]
        a,b = np.array([[split(row) for row in side] for side in pair])
        parts = 1.e4*(a*b).sum(3)
        np.testing.assert_allclose(parts.mean(2).sum(1),x[i,:,:,2].mean(1),rtol=0,atol=1.e-9)
        print('shared symmetric directional')
        print(parts.mean(2).round(5))
        ci('symmetric matched minus swapped',parts[2,1]-parts[3,1])


def main():
    for j,name in enumerate(['role_semanticcross','role_semanticcross_f']):
        show(*read(name,j))


if __name__=='__main__':
    main()
