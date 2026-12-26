# P209. Factorial contrasts condition on the original order of every token.
import numpy as np
from path_pairs import MODES

def split(x):
    v=x.T
    gap=lambda i:v[i]+v[i+3]-v[i+1]-v[i+2]
    return dict(center=v[12]-v[8],pearson=v[16]-v[8],photo_scale=v[16]-v[12],
        visual=v[12]-v[4],control=v[12]-v[7],base_cross=gap(8),center_cross=gap(12),
        pearson_cross=v[16]+v[21]-v[17]-v[20],reduction=gap(8)-gap(12),
        rescue=v[11]-v[9],rescue_center=v[15]-v[13],rescue_pearson=v[21]-v[17],
        q_swap=v[9]-v[8],radius=v[18]-v[8],direction=v[19]-v[8],
        direction_minus_radius=v[19]-v[18],q_interaction=v[9]+v[8]-v[18]-v[19],rescue_change=v[11]-v[9]-v[15]+v[13])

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
