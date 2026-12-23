from pathlib import Path
import hashlib,numpy as np
sha=lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
def run(d):
    r=np.load(d/'selection.npz');s=np.load(d/'span.npz');i=s['indices'][:,0];from experiments.ext1_visual_error_audit import capture as io
    _,labels,src=io.labels();y=labels[src].numpy()[i];x=r['x']
    assert r['ref']==sha(d/'uniform.npz') and r['cache']==s['cache'] and x.shape==(14178,3,3,4) and abs(x).max()<=1.000001
    np.testing.assert_allclose(x[:,:,0,0],np.load(d/'uniform.npz')['x'][:,:,0,1],atol=2e-8)
    totals=np.stack([x[y==c].sum(0) for c in range(25)])
    np.savez(d/'selection_sums.npz',sums=totals,n=np.bincount(y),source=sha(d/'selection.npz'),code=r['code'],ref=r['ref'],cache=r['cache'])
