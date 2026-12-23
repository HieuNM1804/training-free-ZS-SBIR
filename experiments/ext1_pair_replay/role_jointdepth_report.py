"""Paired Ext-1 sensitivity across depth and query class composition."""
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import numpy as np

d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
files=['role_metricshift','role_visualdepth']
refs=['f2d3a8800903ed852b122e9cb7631c2d5dc260eccad74de1649f66c8a01d9809',
      '43cf9e3704e301c6806ac3e985387698593466a204dbe09532521bfca2281d32']
means={}
for name,digest in zip(files,refs,strict=True):
    path=d/(name+'.npz')
    assert sha256(path.read_bytes()).hexdigest()==digest
    f=np.load(path)
    if not means:
        counts=f['n'];names=f['tags'].tolist()
    else:
        np.testing.assert_array_equal(f['n'],counts);names=list('GCR')
    assert counts.shape==(25,) and counts.sum()==14179 and (counts>0).all()
    for k,x in zip(names,f['sums'],strict=True):
        means[k]=100*x[:,[0,2]].astype(float)/counts[:,None]
        assert np.isfinite(means[k]).all()
groups=np.array(list(combinations(range(25),5)))
assert groups.shape==(53130,5)
print('Ext-1 sensitivity only | both positive classes | 5-class groups positive at both depths %, meet margin % | worst 2x all/200 | min mean over 20 all/200')
for left,right,threshold in [('z','B1',4.),('z','product',1.5),('z','U',1.5),('z','h',1.5),('C','G',2.),('R','G',2.),('R','C',2.)]:
    diff=means[left]-means[right]
    avg=diff[groups].mean(1)
    np.testing.assert_allclose(avg.mean(0),diff.mean(0),atol=1e-10)
    worst=np.sort(diff,axis=0)
    cap=(2*worst[:12].sum(0)+worst[12])/25
    minimum=worst[:20].mean(0)
    print(left,right,threshold,int((diff>0).all(1).sum()),'%.3f %.3f'%(100*(avg>0).all(1).mean(),100*(avg>=threshold).all(1).mean()),np.round(cap,4),np.round(minimum,4))
