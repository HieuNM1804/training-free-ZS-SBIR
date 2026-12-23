"""Paired contrasts of frozen z following interventions before the final read."""
from .role_readspread_report import np,d,p,sha,W,ci,matched


def read(name,role,old,base):
    path = d/(name+'.npz')
    f = np.load(path)
    for key,stem in [('code',name),('body','role_contrast'),('rm','refine_measure'),
                     ('ec','role_energyclamp'),('wb','role_writebind'),('nt','native_ties')]:
        assert f[key]==sha(p.with_name(stem+'.py'))
    for k in ['src','g','ck','ref','cache','nt','wb','gpu']:
        np.testing.assert_array_equal(f[k],old[k])
    assert f['role']==role and f['err'].max()<1.e-6
    assert (f['errs']<[1.e-10,1.e-8,1.e-9,1.e-4,1.e-5]).all()
    sums = f['sums']
    ap = f['ap'].astype(float)
    trace = f['trace'].astype(float)
    y = f['g'][f['src']]
    n = np.bincount(y)
    assert trace.shape==(14179 if role=='sketch' else 17100,4)
    assert np.isfinite(trace).all() and trace.min()>=0 and trace[:,0].max()<=1
    assert sums.shape==(4,25,4) and ap.shape==(4,14179)
    assert np.all((sums>=0)&(sums<=n[None,:,None]+1.e-6))
    np.testing.assert_allclose(sums[:,:,0],np.stack([np.bincount(y,v) for v in ap]),atol=.0001,rtol=0)
    np.testing.assert_allclose(sums[3]/n[:,None],base['sums'][5]/n[:,None],atol=1.e-6,rtol=0)
    z = np.load(d/'refine_measure.npz')['x']
    np.testing.assert_allclose(ap[3],z[:,0],atol=1.e-6,rtol=0)
    print(role,f['gpu'],sha(path),'errors',f['errs'],f['err'].max())
    print('B fraction, removal distance of both, L, B',trace.mean(0).round(7))
    if role=='sketch':
        print('max change difference',np.abs(trace[:,1]-old['end']).max())
        np.testing.assert_allclose(trace[:,1],old['end'],atol=1.e-5,rtol=0)
    print('mAP P100 mAP200 P200 empty')
    for tag,s,e in zip(['none','B','L','both'],sums,f['empty']):
        print(tag,(s.sum(0)*100/n.sum()).round(6),e.sum())
    return sums,ap,trace


def effect(key,s,n):
    vals = 100*(W@s)/(W@n)[:,None]
    print(key,' '.join('%.5f [%.5f,%.5f]'%(x[0],*np.quantile(x[1:],[.025,.975])) for x in vals.T),
          (s>0).sum(0))
    return np.quantile(vals[1:,:][:,[0,2]],.025,axis=0).min()>0


def main():
    old = np.load(d/'role_return.npz')
    base = np.load(d/'role_metricshift.npz')
    assert base['tags'][5]=='z' and base['ref']==old['ref']
    n = base['n']
    s,ap,qs = read('role_contrast','sketch',old,base)
    g,_,gs = read('role_contrast_photo','photo',old,base)
    np.testing.assert_array_equal(s[3],g[3])
    for role,arr in [('sketch',s),('photo',g)]:
        print(role)
        a,b,l,x = arr
        bc = ((b-a)+(x-l))/2
        lc = ((l-a)+(x-b))/2
        np.testing.assert_allclose(bc+lc,x-a)
        np.testing.assert_allclose(bc-lc,b-l)
        effect('both - none',x-a,n)
        p1 = effect('mean B',bc,n)
        effect('mean L',lc,n)
        p2 = effect('B - L',b-l,n)
        effect('interaction',x+a-b-l,n)
        print('B dominates at both depths',bool(p1 and p2))
    effect('sketch-photo B-L',s[1]-s[2]-g[1]+g[2],n)
    c = np.load(d/'content_measure.npz')
    np.testing.assert_array_equal(c['s'],old['src'])
    ids,inv,count = np.unique(c['s'],return_inverse=True,return_counts=True)
    labels = old['g'][ids]
    query = np.zeros_like(gs[ids])
    np.add.at(query,inv,qs/count[inv,None])
    for j,k in enumerate(['B fraction','removed both','removed L','removed B']):
        ci('paired photo minus sketch '+k,np.bincount(labels,(gs[ids]-query)[:,j])/100)
    for k,v in [('both',ap[3]),('none',ap[0]),('gain',ap[3]-ap[0])]:
        for group in matched(old['end'][:,None],c['s'],c['y'],v,(c['m']>1).sum(1)):
            ci('AP high-low '+k,group[:,0])


if __name__=='__main__':
    main()
