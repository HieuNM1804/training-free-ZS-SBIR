from pathlib import Path
import numpy as np
import json
from .paired_stats import summarize

base=Path('docs/results/one-sketch')
p=base/'sq_go02'
summarize(p)
ink=np.array(json.loads((base/'connected.json').read_text()))
assert np.array_equal(ink[:,1,0],ink[:,3,0]) and np.array_equal(ink[:,1,0],ink[:,4,0])
closed=ink[:,1,1]<ink[:,0,1]
r=np.load(p/'paired.npz')
r0=np.load(Path('../one-sketch-specificity')/base/'sq_go01/paired.npz')
assert np.array_equal(r['sketches'],r0['sketches'])
z=list(r['modes']).index('Z')
ref={k:float(np.abs(r[k][:,z]-r0[k][:,z]).max()) for k in ['ap_all','ap200','hits200','p100']}
record={'restart_Z_metric_max_delta':ref,'components':ink[:,:,1].mean(0).tolist()}
for name,g in [('fewer',closed),('other',~closed)]:
    delta=r['ap_all'][g].astype(float)-r['ap_all'][g,z,None]
    h=r['hits200'][g]-r['hits200'][g,z,None]
    record[name]={'n':int(g.sum()),'delta_ap':dict(zip(r['modes'].tolist(),(100*delta.mean(0)).tolist())),'net_hits200':dict(zip(r['modes'].tolist(),h.mean(0).tolist()))}
print(record)
(p/'gap_by_group.json').write_text(json.dumps(record,indent=2),encoding='utf8')
