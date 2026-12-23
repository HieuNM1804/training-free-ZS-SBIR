"""Class-wise omission controls. Labels enter after ranking only."""
from .role_readspread_report import p,d,sha,np
import json

def main():
    r=np.load(d/'native_support.npz');y=r['g'][r['s']];assert len(y)==14179 and len(r['g'])==17100
    names=json.loads((d.parent/'ext1-visual-error-audit/results/zero.json').read_bytes())['classes']
    f=d/'role_b1coverage.json';assert sha(f)=='8119293384855024b35671f2f82b0137e69f16e4cb39ebc67b2cce2bb8431fa9'
    j=json.loads(f.read_bytes())['indices'];labels=np.array([j[n.lower().replace('_',' ')] for n in names])
    w,z=[np.load(d/('role_'+t+'sharedcomp.npz'))['idx'] for t in 'bn'];idx=dict(zip(w,z));outside=np.setdiff1d(np.arange(32875),z)
    for key in 'BWN':
        a=key=='N';C=32875 if a else 601
        ids=np.array([idx.get(j,-1) if j<601 else outside[j-601] for j in labels]) if a else np.where(labels<601,labels,-1)
        assert (ids>=0).sum()==(23 if a else 18)
        file=d/('role_'+('n' if a else 'b')+'omitpanel.npz');v=np.load(file)
        assert v['code']==sha(p.with_name('role_bomitpanel.py')) and v['dev']==str(int(a)) and v['ck']==r['ck'] and v['ref']==sha(d/'native_support.npz')
        print(key,sha(file),str(v['gpu']))
        rows=[]
        for seed in [43,44]:
            f=np.random.default_rng(seed).permutation(C)%16;x=v[key+str(seed)]
            assert x.shape==(14179,17) and np.isfinite(x).all() and x.min()>=0 and x.max()<1.000001
            err=abs(x[:,0]-r[key][:,0]);print('mae, max',seed,err.mean(),err.max());assert err.mean()<2e-5
            t=[]
            for i,j in enumerate(ids):
                if j<0:continue
                h=y==i;own=f[j];other=x[h,1:].mean(0);ctrl=np.delete(other,own).mean()
                t.append(100*np.array([x[h,0].mean(),ctrl,other[own],ctrl-other[own],other[own]-r['W'][h,0].astype(float).mean()]))
            rows.append(t)
        print('base, control, omitted, cost, remaining vs W, cost43, cost44')
        for name,b,c in zip(np.array(names)[ids>=0],*rows):print(name,np.round(np.r_[(b+c)/2,b[3],c[3]],4))
if __name__=='__main__':main()
