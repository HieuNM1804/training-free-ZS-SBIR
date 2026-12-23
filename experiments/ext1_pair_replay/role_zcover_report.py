"""Reconcile original depth, ties in the diagnostic, and change at each positive."""
from .role_zsupport_report import p,d,np,sha,intervals,line,read as support


def read():
    f=np.load(d/'role_zcover.npz')
    s,den=support()
    for k in ['cache','g','src','gpu','seed','ref','nt','rm','ck']:
        np.testing.assert_array_equal(f[k],s[k])
    for k,name in [('code','role_zcover'),('sets','role_zset'),('support','role_zsupport')]:
        assert f[k]==sha(p.with_name(name+'.py'))
    for ref,n in zip(f['prior'],['role_zwinner','role_zset','role_zset_ctrl','role_zsupport'],strict=True):
        assert ref==sha(d/(n+'.npz'))
    assert f['err'].max()<1.e-6
    # Same bracket eligibility, but two negatives in a rounded bin can swap.
    # Their winning token need not coincide. Audit these changes separately.
    np.testing.assert_array_equal(f['pairs'][:,0,0],s['counts'][:,0,0])
    np.testing.assert_allclose(f['deltas'][:,0,0,0],s['sums'][:,0,0,0,0],rtol=0,atol=1.e-8)
    print('eligible in both, nearest negative labels by token group',
          f['pairs'][:,0].sum(0),s['counts'][:,0,:3].sum(0))
    print('loss contribution difference pp by group',
          100*(f['deltas'][:,0,:,0]-s['sums'][:,0,0,:3,0]).sum(0)/len(f['src']))
    v=f['sums']
    np.testing.assert_allclose(v[:,:,0],v[:,:,1]+v[:,:,2],rtol=0,atol=1.e-8)
    np.testing.assert_allclose(v[:,:,2],v[:,:,3]+v[:,:,4],rtol=0,atol=1.e-8)
    n=den[:,1]
    y=f['g'][f['src']]
    m=np.bincount(f['g'])
    np.testing.assert_array_equal(f['counts'].sum(1),np.bincount(y)*m)
    np.testing.assert_allclose(v[:,:,:2].sum(1),den[:,::-1],rtol=0,atol=1.e-8)
    for k,name,r in [(5,'role_zset',0),(10,'role_zset_ctrl',1)]:
        np.testing.assert_allclose(v[:,:,k+1]+v[:,:,k+2],v[:,:,k],rtol=0,atol=1.e-8)
        np.testing.assert_allclose(v[:,:,k+3]+v[:,:,k+4],v[:,:,k],rtol=0,atol=1.e-8)
        old=np.load(d/(name+'.npz'))['sums'][r,:,0]
        np.testing.assert_allclose(v[:,:,[2,k]].sum((1,2)),old,rtol=0,atol=1.e-4)
    return f,n


def main():
    f,n=read()
    print(sha(d/'role_zcover.npz'),f['gpu'],'AP per-query errors',f['err'])
    v=f['sums']
    for idx,name in [([0,1,2,3,4],'all'),([0,1],'raw brackets')]+[([k],s) for k,s in enumerate(f['groups'])]:
        u=v[:,idx].sum(1)
        print(name,'positive count',f['counts'][:,idx].sum(),'of',f['counts'].sum())
        print('covered loss%',line(intervals(np.column_stack([v[:,:,1].sum(1),100*u[:,1]]))[0]))
        for label,val in zip(f['tags'],intervals(np.column_stack([n,100*u])),strict=True):
            print(label,line(val))
    for k,name in enumerate(('all','same','different within prior')):
        for sel,tag in [([0],'old'),([1],'new'),([0,1],'both')]:
            rows=f['deltas'][:,sel,k].sum(1)
            print('brackets',tag,name,'pairs',f['pairs'][:,sel,k].sum(),'loss%',
                  line(intervals(np.column_stack([v[:,:,1].sum(1),100*rows[:,0]]))[0]))
            a=intervals(rows)
            for i,s in enumerate(f['names']):
                if s!='residual':
                    print(s,line(a[i]),'win%',line((1+a[i+len(f['names'])])*50))
                else:
                    assert abs(a[i]).max()==0


if __name__=='__main__':
    main()
