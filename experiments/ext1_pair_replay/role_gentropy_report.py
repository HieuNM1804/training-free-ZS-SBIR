"""Check each endpoint against the independent affine experiment and report paired intervals."""
from .role_leader_report import d,p,sha,np,r,ci

def report():
    for dev,k in enumerate('bn'):
        f=d/f'role_{k}gentropy.npz';a=np.load(f);b=np.load(d/f'role_{k}affine.npz')
        assert a['code']==sha(p.with_name('role_bgentropy.py')) and a['ref']==sha(d/'native_support.npz')
        assert a['ev']==r['ev'] and a['ck']==r['ck'] and str(a['dev'])==str(dev)
        assert a['err']<2e-6 and all(a['file'+j]==b['file'+j] for j in 'qg')
        for name,j in [('base','4'),('full','3')]:
            assert np.array_equal(a[name],b[k.upper()+j])
        print(k,a['gpu'],sha(f))
        for key in (j for j in a.files if j.startswith('track')):
            z,t,e,s=a[key].T;assert np.isfinite(a[key]).all() and (s>0).all() and abs(t-e).max()<1e-4
            assert len(s)==(14179 if key[-1]=='q' else 17100)
            print(key,'initial/target/error',round(float(z.mean()),5),round(float(t.mean()),5),float(abs(t-e).max()))
        for j in (0,2):
            print('AP' if not j else 'sourceAUC');u=a['base'][:,j].astype(float)
            for key in ('base','q','g','full','direction','concentration'):
                v=a[key][:,j].astype(float);assert np.isfinite(v).all() and v.min()>=0 and v.max()<=1
                ci(key,v,u)
            ci('dir - conc',a['direction'][:,j].astype(float),a['concentration'][:,j].astype(float))
            ci('q - g',a['q'][:,j].astype(float),a['g'][:,j].astype(float))
if __name__=='__main__':report()
