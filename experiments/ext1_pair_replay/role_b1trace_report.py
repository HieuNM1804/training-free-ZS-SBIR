"""Audit name accessibility at 25 fixed positions. No selection over blocks."""
from .role_readspread_report import d,p,sha,np,W


def read(role):
    stem = 'role_b1trace'+('_photo' if role else '')
    path = d/(stem+'.npz')
    f = np.load(path)
    a = np.load(d/'role_b1atoms.npz')
    for key in ('src','g','inv','pv','nt','ref','cache','ck','gpu'):
        np.testing.assert_array_equal(a[key],f[key])
    for key,name in [('code',stem),('body','role_b1trace'),('bd','role_bindingdepth'),('wb','role_writebind')]:
        assert f[key]==sha(p.with_name(name+'.py'))
    assert f['role']==role and f['bank']==sha(d/'role_b1atoms.npz')
    print(stem,sha(path),f['gpu'],'states',f['states'])
    w = np.load(d/'role_b1access.npz')
    s = f['sums']
    n = np.bincount(f['g'][f['src']])
    assert s.shape==(25,2,25,6) and np.min(s)>-1.e-8
    assert np.max(s-n[None,None,:,None])<1.e-6
    np.testing.assert_allclose(np.diff(s[...,0],axis=0),s[1:,...,2]-s[1:,...,3],atol=1.e-8,rtol=0)
    assert np.min(s[...,4]-s[...,0])>-1.e-9 and np.min(np.diff(s[...,4],axis=0))>-1.e-9
    log = np.log(np.arange(1,602))
    for j,i in enumerate([[0,2],[1,5]][role]):
        b = w['sums'][i,0,:,:,0]
        np.testing.assert_allclose(s[-1,j,:,0],b[:,0],atol=1.e-8,rtol=0)
        r = ((b[:,[-1]]-b[:,:-1])*np.diff(log)).sum(1)/log[-1]
        if role==0 and j==1:
            audit = d/'role_b1trace_audit.npz'
            f2 = np.load(audit)
            assert f2['code']==sha(p.with_name('role_b1trace_audit.py'))
            for k in ('cache','body','states','gpu'):
                np.testing.assert_array_equal(f2[k],f[k])
            assert f2['old']==sha(path) and f2['disagreements'][2]==0
            np.testing.assert_allclose(f2['sums'][0],s[-1,j,:,:2],atol=1.e-8,rtol=0)
            np.testing.assert_allclose(f2['sums'][1],np.column_stack([b[:,0],r]),atol=1.e-8,rtol=0)
            print('batch check',sha(audit),f2['delta'],f2['disagreements'],'R change',
                  100*(s[-1,j,:,1]-r).sum()/n.sum())
        else:
            np.testing.assert_allclose(s[-1,j,:,1],r,atol=1.e-8,rtol=0)
    return s,n


def show(name,x,n):
    assert x.shape==(25,)
    a = 100*(W@x)/(W@n)
    print(name,'%.5f [%.5f,%.5f]'%(a[0],*np.quantile(a[1:],[.025,.975])),int((x>0).sum()))


def main():
    a,n = read(0)
    b,m = read(1)
    np.testing.assert_array_equal(n,m)
    for j,name in enumerate(['B1','W']):
        print(name,'H regret positive negative max switch, sketch then photo')
        s,pic = a[:,j],b[:,j]
        for k,row in enumerate(np.concatenate([s,pic],2).sum(1)):
            print('input' if k==0 else str((k+1)//2)+('A' if k%2 else 'M'),
                  ' '.join('%.4f'%v for v in 100*row/n.sum()))
        for left,right,key in ((22,23,'attn'),(23,24,'mlp'),(22,24,'block')):
            print(key)
            for label,u in [('sketch',s),('photo',pic),('photo minus sketch',pic-s)]:
                delta = u[right]-u[left]
                show(label+' H',delta[:,0],n)
                show(label+' R',delta[:,1],n)
        for tag,u in [('sketch',s),('photo',pic)]:
            show(tag+' higher earlier winner incl initial',u[-1,:,4]-u[-1,:,0],n)
            show(tag+' loss on last attention',u[-2,:,3],n)
            show(tag+' loss on last MLP',u[-1,:,3],n)


if __name__=='__main__':
    main()
