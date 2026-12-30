"""P1053. Descriptive post hoc audit only. Read stored per-query AP, no inference."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np


def audit(k):
    paths = [Path(f'../{name}/{prefix}{k}.npz') for name, prefix in
             [('P1052','p1052'), ('P1028','p1028'), ('P865','p865b')]]
    a, r, z = [np.load(p, allow_pickle=False) for p in paths]
    y = a['y']
    assert np.array_equal(y, r['y']) and np.array_equal(y, z['y'])
    rank = r['out'][:,5]
    v = a['ap'][:,0,23].astype(float)*100
    base = z['ap'][:,0].astype(float)*100
    assert np.max(abs(v/100-r['out'][:,3])) < 1e-5
    assert np.allclose([v.mean(),base.mean()], [[76.442,75.101],[75.322,73.286]][k],atol=.001)
    c = [25,21][k]
    assert np.array_equal(np.unique(y),np.arange(c))
    group = rank>32
    mid = (rank>=2)&(rank<=32)
    count = lambda mask, x:np.bincount(y[mask],weights=x[mask],minlength=c)
    n = count(group, np.ones(len(y)))
    m = count(mid, np.ones(len(y)))
    common = (n>0)&(m>0)
    cls = np.random.default_rng(42).integers(c,size=(10000,c))
    rows = []
    for name, score in [('P376',v),('Z',base)]:
        loss = count(group,100-score)
        total = np.bincount(y,weights=100-score)
        perc = 100*loss[cls].sum(1)/total[cls].sum(1)
        lo,hi = np.percentile(perc,[2.5,97.5])
        gap = count(mid,score)[common]/m[common] - count(group,score)[common]/n[common]
        rows.append([k+1,name,len(y),int(n.sum()),group.mean()*100,score.mean(),score[group].mean(),score[mid].mean(),loss.sum()/len(y),100*loss.sum()/total.sum(),lo,hi,int(common.sum()),int(sum(gap>0)),np.median(gap),(80-score.mean())/group.mean()])
    return rows, {str(p.as_posix()):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


with open('loss.csv','w',newline='') as f:
    w = csv.writer(f)
    w.writerow('ext method n after32 share map map_after32 map_2_32 loss_points loss_pct lo hi classes lower median_gap needed_for_80'.split())
    hashes = {}
    for k in range(2):
        rows, inputs = audit(k)
        hashes.update(inputs)
        w.writerows(rows)
Path('inputs.json').write_text(json.dumps(hashes,indent=2)+'\n')
