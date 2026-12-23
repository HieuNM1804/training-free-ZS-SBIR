"""Optional lossless per-class sums of sufficient statistics for the paired bootstrap."""
import io
import hashlib
import numpy as np

def compress(raw,ref):
    def sha(b):return hashlib.sha256(b).hexdigest()
    r=np.load(io.BytesIO(ref));f=np.load(io.BytesIO(raw))
    assert f['ref']==sha(ref)
    g=r['g'];s=r['s']
    saved={key:f[key] for key in f.files if key not in ['q','g']}
    for k,y in [('q',g[s]),('g',g)]:
        X=f[k];assert X.shape==(len(y),2,12) and np.isfinite(X).all()
        assert X[:,:,0].min()>0 and X[:,:,0].sum(1).max()<=1+1e-10
        rows=[]
        for v in [X.sum(1),X[:,0],X[:,1]]:
            coeff=v.copy();coeff[:,1:]/=v[:,:1]
            z=np.stack([np.bincount(y,val,minlength=25) for val in coeff.T],1)
            rows.append(z)
        saved[k]=np.stack(rows)
    out=io.BytesIO()
    np.savez_compressed(out,**saved,raw=sha(raw))
    return out.getvalue()

if __name__=='__main__':
    from pathlib import Path
    root=Path('results')
    data=compress((root/'route_transfer.npz').read_bytes(),(root/'native_support.npz').read_bytes())
    dest=root/'route_totals.npz'
    if not dest.exists():dest.write_bytes(data)
    assert dest.read_bytes()==data
    print('statistics',len(data),hashlib.sha256(data).hexdigest())
