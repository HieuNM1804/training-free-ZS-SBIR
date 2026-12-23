"""Recheck scale and compare AP within sources, controlling for repeated inputs."""
from pathlib import Path
from hashlib import sha256
import numpy as np

p = Path(__file__).resolve()
d = p.parents[2]/'docs/results/ext1-pair-replay'
W = np.vstack([np.ones(25), np.random.default_rng(42).multinomial(25, np.full(25, .04), 5000)])/25


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def ci(key,x):
    assert x.shape==(25,)
    z = W@x
    print(key, '%.6f [%.6f,%.6f]'%(z[0], *np.quantile(z[1:],[.025,.975])), (x > 0).sum())


def matched(x,s,y,ap,repeat):
    # All pairs of independently processed sketches. A tie contributes zero.
    groups = [np.flatnonzero(s==i) for i in np.unique(s)]
    assert len(groups)==2500
    rows = [[],[]]
    counts = np.zeros(2,int)
    for v in groups:
        assert len(np.unique(y[v]))==1
        i,j = np.triu_indices(len(v),1)
        if not len(i):
            continue
        u,w = v[i],v[j]
        value = np.sign(x[u]-x[w]) * (ap[u]-ap[w])[:,None] * 100
        for k,mask in enumerate([np.ones(len(i),dtype=bool),repeat[u]==repeat[w]]):
            if mask.any():
                rows[k].append((int(y[v[0]]),value[mask].mean(0)))
                counts[k] += int(mask.sum())
    for k,t in enumerate(rows):
        n = np.bincount([i for i,_ in t],minlength=25)
        assert n.min()>0
        print('equal repeat?',k,'pairs',counts[k],'sources',len(t),'min by class',n.min())
        yield np.stack([np.mean([v for j,v in t if j==i],axis=0) for i in range(25)])


def main():
    path = d/'role_readspread.npz'
    f = np.load(path)
    b = np.load(d/'role_bindingdepth.npz')
    c = np.load(d/'content_measure.npz')
    r = np.load(d/'radial.npz')
    for key,stem in [('code','role_readspread'), ('wb','role_writebind'),('bd','role_bindingdepth')]:
        assert f[key] == sha(p.with_name(stem+'.py'))
    assert f['fixed']==sha(p.parents[2]/'tf_sbir/static_patch_read.py')
    assert f['fs']==sha(p.parents[1]/'ext1_visual_error_audit/mvp/freeze.py')
    assert b['ck']==f['ck'] and c['sketch']==f['sk']==r['sketch'] and c['photo']==f['ph']==r['photo']
    assert f['e'][:,1:].max()==0 and f['e'][:,0].max()<1.e-4
    assert c['code']==sha(p.with_name('content_measure.py'))
    assert r['code']==sha(p.with_name('radial.py'))
    np.testing.assert_array_equal(r['src'], c['s'])
    np.testing.assert_array_equal(r['y'], c['y'])
    np.testing.assert_allclose(r['a'][3,:,:2],c['x'][:,0,:2],atol=3.e-7,rtol=0)
    print(f['gpu'],sha(path),f['e'].max(0))
    a, x, al = f['a'], f['x'].astype(float), f['als']
    assert a.shape==(3,25,11) and x.shape==(14179,11) and al.shape==(25,2,5)
    np.testing.assert_allclose(a[...,0],b['a'][:,:,-1,3]/2,atol=2.e-7,rtol=0)
    np.testing.assert_allclose(a[...,1],a[...,0]+a[...,2],atol=1.e-10)
    np.testing.assert_allclose(x.mean(0),f['raw'][0],atol=1.e-6)
    labels = ['log v','log s2','log s2/v','log raw var','log V var','V fraction',
              'head count','mean count','head KL','mean KL','JS']
    print(labels)
    print('sketch, paired photo, gallery',np.round(a.mean(1),6))
    print('source minus sketch')
    dt = a[1]-a[0]
    for i,k in enumerate(labels):
        ci(k,dt[:,i])
    ci('spread minus half log s2',dt[:,0]-.5*dt[:,1])
    print('matched sketch scale, first change v only then change s2 instead')
    print(al.mean(0))
    for j,key in enumerate(['v','s2']):
        for i,k in enumerate(labels[6:]):
            ci(key+' shift '+k,al[:,j,i]-a[0,:,6+i])
    for group in matched(x,c['s'],c['y'],r['a'][3,:,0].astype(float),(c['m']>1).sum(1)):
        for i,k in enumerate(labels):
            ci('AP high-low '+k,group[:,i])


if __name__ == '__main__':
    main()
