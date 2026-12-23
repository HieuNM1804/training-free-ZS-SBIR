"""Post-evaluation envelope only, no access to or changes to retrieval scores."""
from .role_readspread_report import np,d,p,sha,W


def main():
    for name in ['role_contrast','role_contrast_photo']:
        path = d/(name+'.npz')
        f = np.load(path)
        assert f['body']==sha(p.with_name('role_contrast.py'))
        assert f['code']==sha(p.with_name(name+'.py'))
        y = f['g'][f['src']]
        n = np.bincount(y)
        a = f['ap'].astype(float)
        assert a.shape==(4,14179) and (a>=0).all() and a.max()<=1.000001
        print(f['role'],sha(path),'baseline',round(100*a[3].mean(),6))
        for key,x in [('upper',a.max(0)-a[3]),('downside',a[3]-a.min(0)),
                      ('best fixed by class',None),('any strict gain',a.max(0)>a[3])]:
            if x is None:
                sums = np.stack([np.bincount(y,v) for v in a])
                val = sums.max(0)-sums[3]
            else:
                val = np.bincount(y,x)
            assert (val>=0).all()
            v = 100*(W@val)/(W@n)
            print(key,'%.6f [%.6f,%.6f]'%(v[0],*np.quantile(v[1:],[.025,.975])),
                  'classes >=1.5',int((100*val/n>=1.5).sum()))


if __name__=='__main__':
    main()
