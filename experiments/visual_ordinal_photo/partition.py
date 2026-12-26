"""P217. One order versus the empirical two-order profile."""
import numpy as np
from path_pairs import MODES

def split(x):
    v=x.T
    return dict(single=v[10]-v[8],profile=v[9]-v[8],cone=v[11]-v[8],
        simplification=v[10]-v[9],shape=v[11]-v[10],query=v[12]-v[8],
        alt_profile=v[13]-v[9],alt_single=v[14]-v[10],alt_cone=v[15]-v[11],
        interaction=v[14]-v[10]-v[12]+v[8],center_single=v[16]-v[10],
        center_cone=v[17]-v[11],center_alt_single=v[18]-v[14],center_alt_cone=v[19]-v[15])

def assess(meta,z,bs):
    from report import write
    assert meta['modes']==list(MODES)
    h=z['path_data'].astype(float)
    arrays=dict(ap=100*z['ap_all'].astype(float),ap200=100*z['ap200'].astype(float),
        hits=z['hits200'].astype(float),deep=100*h[:,3,:,1],margin=h[:,5,:,0],source=100*h[:,7,:,2],
        shallow=100*h[:,4,:,1],rank=h[:,7,:,0],within_rank=h[:,7,:,1],other=100*h[:,7,:,5])
    arrays.update({f:100*z[f].astype(float) for f in meta['fields'][-4:]})
    out={k:{name:bs.ci(bs.total(delta)) for name,delta in split(x).items()} for k,x in arrays.items()}
    write('factorial.json',out)
    return out
