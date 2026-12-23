"""Attribute the paired photo advantage with disjoint source halves."""
from .role_readspread_report import d,p,sha,np,ci,W


def read(part):
    name = 'role_b1paired'+('_fix' if part else '')
    ref = np.load(d/'role_b1access.npz')
    path = d/(name+'.npz')
    f = np.load(path)
    for key in ('nt','pv','inv','src','g','ck','ref','cache','gpu'):
        np.testing.assert_array_equal(f[key],ref[key])
    for key,stem in [('rs','role_rivalshift'),('code',name),('body','role_b1paired')]:
        assert f[key]==sha(p.with_name(stem+'.py'))
    assert f['part']==part and f['errors'].max()<1.e-9
    assert list(f['tags'])==[['B1','W'],['D','F']][part]
    idx = np.unique(f['src'])
    cl = f['g'][idx]
    assert len(idx)==2500 and np.all(np.bincount(cl)==100)
    for mask in f['halves']:
        assert (np.bincount(cl[mask==1])==50).all() and (np.bincount(cl[mask==0])==50).all()
    x = f['tables'].reshape(2,2,2,2,2,25,4)
    assert np.isfinite(x).all() and x.min()>=-1.e-8 and x.max()<=1+1.e-8
    np.testing.assert_allclose(x[:,:,:,0,:,:,2],x[:,:,:,1,:,:,2],atol=1.e-9,rtol=0)
    assert np.min(x[...,2]-x[...,0])>=-1.e-8
    print(name,sha(path),f['gpu'],f['errors'].max())
    return x.mean(2)*100,f['halves']


def main():
    a,mask = read(0)
    b,m = read(1)
    np.testing.assert_array_equal(mask,m)
    for tag,views in zip(('B1','W','D','F'),np.concatenate([a,b])):
        print(tag,'order SS SP PS PP')
        for seed,view in enumerate(views,42):
            vals = view.reshape(4,25,4)
            print(seed,'H D U R')
            print(vals.mean(1).round(5))
            effects = []
            for name,ix,sign in [('H',0,1),('D',1,1),('-R',3,-1)]:
                ss,sp,ps,pp = sign*vals[:,:,ix]
                g,h = ps-ss,pp-sp
                avg,same = (g+h)/2,(h-g)/2
                np.testing.assert_allclose(avg+same,h,atol=1.e-10)
                if seed==42:
                    for key,x in [('PS-SS',g),('PP-SP',h),('avg',avg),('same',same)]:
                        ci(name+' '+key,x)
                else:
                    print(name,'PS-SS PP-SP avg same',np.mean([g,h,avg,same],1).round(5))
                effects.append(avg)
            ci('H avg minus D avg',effects[0]-effects[1])


if __name__=='__main__':
    main()
