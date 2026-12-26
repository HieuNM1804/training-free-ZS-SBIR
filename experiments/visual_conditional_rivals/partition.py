"""P208. Compare shared competitors, marginal ranks and matched profiles."""
import numpy as np
from path_pairs import MODES

def split(x):
    v=x.T
    return dict(joint=v[9]-v[8],rival_identity=v[9]-v[12],token_assignment=v[9]-v[15],
                query=v[10]-v[8],photo=v[11]-v[8],interaction=v[9]+v[8]-v[10]-v[11],
                id_q_given_p=v[9]-v[19],id_p_given_q=v[9]-v[18],
                id_q=v[18]-v[12],id_p=v[19]-v[12],id_cross=v[9]+v[12]-v[18]-v[19],
                rank_only=v[12]-v[8],profile_only=v[15]-v[8],
                fixed=v[9]-v[5],visual=v[9]-v[4],native=v[9]-v[0])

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
