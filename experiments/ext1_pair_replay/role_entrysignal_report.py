"""Conditional differences for the same-source sketches that disagree about radius and angle."""
from .role_readspread_report import d, p, sha, W, np


def pairs(x,y,s,ap,repeat):
    conditions = ['equal','all']
    keys = ['raw','unit','radial','radial fraction','angle term','coupling','mean radius',
            'raw unit disagree','radius unit disagree']
    for cond in conditions:
        data = []
        for src in np.unique(s):
            g = np.flatnonzero(s==src)
            i,j = np.triu_indices(len(g),1)
            if not len(i):
                continue
            a, b = g[i],g[j]
            same = repeat[a]==repeat[b] if cond=='equal' else np.ones(len(i),dtype=bool)
            sign = np.sign(x[a]-x[b])
            u = sign[:,[1,9,3,7,4,6,10,1,3]]
            ok = np.broadcast_to(same[:,None], u.shape).copy()
            ok[:,7:] &= (u[:,7:]*u[:,1:2])<0
            values = (u*ok)[:,:,None] * (ap[a]-ap[b])[:,None,:]*100
            data.append((y[g[0]],ok.sum(0),values.sum(0)))
        counts = np.zeros((25,len(keys)))
        totals = np.zeros((25,len(keys),2))
        npairs = np.zeros(len(keys))
        for cl,n,v in data:
            counts[cl] += n>0
            npairs += n
            totals[cl] += v/n.clip(min=1)[:,None]
        print(cond,'pairs sources classes, R then z')
        for k,key in enumerate(keys):
            have = counts[:,k]>0
            value = totals[:,k]/counts[:,k,None].clip(min=1)
            w = W@have
            vals = (W@value)[w>0]/w[w>0,None]
            ci = np.vstack([vals[0],np.quantile(vals[1:],[.025,.975],axis=0)]).T
            print(key,int(npairs[k]),int(counts[:,k].sum()),int(have.sum()),
                  ' '.join('%.5f [%.5f,%.5f]'%tuple(z) for z in ci),(value>0).sum(0))


def main():
    path = d/'role_entrysignal.npz'
    f = np.load(path)
    b = np.load(d/'role_inputradius.npz')
    c = np.load(d/'content_measure.npz')
    ref = np.load(d/'role_rgb_api.npz')
    for key,stem in [('code','role_entrysignal'),('entry','role_inputradius'),('wb','role_writebind')]:
        assert f[key] == sha(p.with_name(stem+'.py'))
    assert f['ck']==b['ck']==ref['ck'] and f['e'].max()<1.e-8
    assert f['sk']=='ca726b9f1c001f13af5c58035cf7b1ec996f15cae2b38f7007a4c892c5115576'
    x = f['x'].astype(float)
    assert x.shape==(14179,12) and np.isfinite(x).all()
    np.testing.assert_allclose(x.mean(0),b['means'][0,:12],rtol=2.e-7,atol=2.e-7)
    np.testing.assert_allclose(x[:,3]+x[:,4],x[:,1],rtol=2.e-7,atol=2.e-7)
    ap = ref['x'][:,:,0].T.astype(float)
    z = np.load(d/'refine_measure.npz')['x'][:,0]
    np.testing.assert_allclose(ap[:,1],z,atol=2.e-5,rtol=0)
    ap[:,1] = z
    print(f['gpu'],sha(path),f['e'],ap.mean(0))
    pairs(x,c['y'],c['s'],ap,(c['m']>1).sum(1))


if __name__=='__main__':
    main()
