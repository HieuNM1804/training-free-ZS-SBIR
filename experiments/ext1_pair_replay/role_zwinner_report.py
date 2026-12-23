"""Read stored Ext-1 results, with clustered paired inference on class totals."""
from .role_readspread_report import p,d,sha,np,W


def read():
    path = d/'role_zwinner.npz'
    f = np.load(path)
    ref = np.load(d/'native_support.npz')
    for k,n in [('code','role_zwinner'),('rm','refine_measure'),('nt','native_ties')]:
        assert f[k]==sha(p.with_name(n+'.py'))
    for k in ['ck','cache','gpu','g']:
        np.testing.assert_array_equal(f[k],ref[k])
    np.testing.assert_array_equal(ref['s'],f['src'])
    assert f['seed']==42 and f['ev']==ref['ev'] and f['ref']==sha(d/'native_support.npz')
    assert f['err']<1.e-6 and f['norm']<1.e-5
    full = np.load(d/'refine_measure.npz')['x']
    np.testing.assert_allclose(f['baseline'][:,:2],full[:,:2],atol=3.e-7,rtol=0)
    assert f['cf'].shape==(14179,4,4) and np.all((f['cf']>=0)&(f['cf']<=1.000001))
    y = f['g'][f['src']]
    hit = f['g'][f['first']]==y
    assert (hit==(f['g'][f['rival']]!=y)).all()
    b,v,R,G = f['terms'].astype(float).transpose(2,0,1)
    assert f['ranks'].shape==(14179,3,3)
    assert (f['ranks'][:,:2,0]==1).all() and (f['ranks'][:,2,0]>1).all()
    assert (f['word'][:,0]!=f['word'][:,1]).all() and (v[:,0]>=v[:,1]).all()
    assert (v>0).all() and (v<=1).all()
    np.testing.assert_allclose(f['query'][:,:,2].astype(float)*f['gallery'][:,:,2],b*v,rtol=1.e-5)
    np.testing.assert_allclose(b,R+b*v,rtol=1.e-4,atol=1.e-9)
    np.testing.assert_allclose(R,G*(1-f['gallery'][:,:,1].astype(float)),atol=1.e-7,rtol=2.e-5)
    cases = np.load(d/'role_zexample.npz')
    for h,j in enumerate(cases['queries']):
        assert f['first'][j]==cases['ids'+str(h)][0 if hit[j] else 1]
        np.testing.assert_allclose(b[j,0],max(cases['scores'+str(h)][0]),rtol=1.e-4)
    return f,y,hit


def avg(y,x,keep=None,scale=100):
    if keep is None:
        keep = np.ones(len(x),bool)
    k = np.bincount(y[keep],minlength=25)
    a = np.bincount(y[keep],x[keep],minlength=25)
    den = W@k
    res = scale*(W@a)[den>0]/den[den>0]
    assert len(res)>4950
    return '%.5f [%.5f,%.5f] %d/%d'%(res[0],*np.quantile(res[1:],[.025,.975]),(a>0).sum(),(k>0).sum())


def main():
    f,y,hit = read()
    print('sha',sha(d/'role_zwinner.npz'),f['gpu'],'max AP check',f['err'],'norm',f['norm'])
    b,x = f['baseline'].astype(float),f['cf'].astype(float)
    q,g = f['query'].astype(float),f['gallery'].astype(float)
    t,rank = f['terms'].astype(float),f['ranks'].astype(float)
    w = f['word'][:,0]
    print('mean AP P100 AP200 P200')
    for name,v in zip(['z','R1','G1','R2','G2'],[b]+list(x.transpose(1,0,2))):
        print(name,(v.mean(0)*100).round(5))
    print('top1 hit',hit.sum(),len(hit),avg(y,hit))
    for label,mask in [('all',np.ones_like(hit)),('right',hit),('wrong',~hit)]:
        print('group',label,mask.sum())
        for key,a in [('majority',t[:,0,1]>.5),('share',t[:,0,1]),('native',w>=601),
                      ('top raw',q[:,0,3]==1),('top p',q[:,0,4]==1),('top z',q[:,0,5]==1),
                      ('p>1 & raw=1',(q[:,0,4]>1)&(q[:,0,3]==1)),
                      ('p>100',q[:,0,4]>100),('photo p=1',g[:,0,4]==1),
                      ('same leader as rival',w==f['word'][:,2])]:
            print(key,avg(y,a,mask))
        print('rank median q L,p,z',np.median(q[mask,0,3:],0),'R G rank1 median',np.median(rank[mask,0,1:],0))
        for i in [0,2]:
            v=b[:,i]
            for j in range(4 if label=='all' else 2):
                a = x[:,j,i]-v
                print(['@all','@200'][i//2],['R1','G1','R2','G2'][j],avg(y,a,mask),
                      'oracle',avg(y,a.clip(min=0),mask),'damaged',avg(y,a.clip(max=0),mask))
            print('G1 - R1',avg(y,x[:,1,i]-x[:,0,i],mask))
    print('oracle remove when wrong vs correct (global contribution)')
    for j in range(2):
        a = x[:,j,0]-b[:,0]
        for k,m in [('wrong',~hit),('correct',hit)]:
            print(j,k,'net',avg(y,a*m),'recover',avg(y,a.clip(min=0)*m),'harm',avg(y,a.clip(max=0)*m))
    # Same query, strongest positive compared to strongest negative.
    # Each target loses its own leading term. Use within-ranking changes.
    def diff(x):
        return np.where(hit,x[:,0]-x[:,2],x[:,2]-x[:,0])
    for key,keep in [('all',np.ones_like(hit)),('majority both',(t[:,[0,2],1]>.5).all(1)),
                     ('same top word',w==f['word'][:,2]),('distinct top words',w!=f['word'][:,2])]:
        print('paired + minus -',key,keep.sum())
        for label,v,scale in [('full log score',np.log(t[:,:,0]),1),
                              ('share',t[:,:,1],100),('base log rank',np.log(rank[:,:,0]),1),
                              ('R log rank',np.log(rank[:,:,1]),1),('G log rank',np.log(rank[:,:,2]),1),
                              ('R log score change',np.log(t[:,:,2]/t[:,:,0]),1),
                              ('G log score change',np.log(t[:,:,3]/t[:,:,0]),1)]:
            print(label,avg(y,diff(v),keep,scale))


if __name__=='__main__':
    main()
