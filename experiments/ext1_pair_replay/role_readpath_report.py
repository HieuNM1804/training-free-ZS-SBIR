from .role_tailword_report import np,d,p,sha,summary


def report():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];parts=[]
    for name,k in [('b','W'),('n','N')]:
        o=np.load(d/('role_'+name+'readpath.npz'))
        assert o['code']==sha(p.with_name('role_breadpath.py')) and o['dev']==str(int(k=='N'))
        assert o['ref']==sha(d/'native_support.npz') and o['ev']==r['ev'] and o['ck']==r['ck']
        z=o['a'].astype(float);assert np.isfinite(z).all() and z.shape==(4,14179,2)
        np.testing.assert_array_equal(z[3],r[k][:,:2])
        baseline=np.load(d/('role_n'+('termreader' if k=='W' else 'termshift')+'.npz'))['a']
        np.testing.assert_array_equal(z[[0,3]],baseline[:,:2].transpose(1,0,2))
        print(k,o['gpu'],'top ties',o['ties'],'AP, P100',np.round(z.mean(1)*100,6))
        lo,order,levels,hi=z[:,:,0];a=(order-lo+hi-levels)/2;b=(levels-lo+hi-order)/2
        np.testing.assert_allclose(a+b,hi-lo,atol=1.e-12)
        parts.append(np.stack([a,b,b-a,hi-lo,hi-order-levels+lo]))
    for sys,v in zip(('W','Z','Z-W'),[*parts,parts[1]-parts[0]]):
        for lab,w in zip(('order','levels','levels-order','total','interaction'),v):summary(y,sys+' '+lab,w)


if __name__=='__main__':report()
