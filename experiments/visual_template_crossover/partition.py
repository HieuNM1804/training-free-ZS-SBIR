"""P210. Contrast a matched vocabulary with a common orthogonal control."""
import numpy as np
from path_pairs import MODES

def split(x):
    result={}
    for key,idx in {'DP':[5,9,10,11],'DD':[12,13,14,15],'PP':[16,17,18,19],'PD':[20,21,22,23]}.items():
        a,b,c,d=x[:,idx].T
        # Main contrast 01 versus 10 and four edges.
        result.update({key+'_asym':c-b,key+'_q0':a-b,key+'_q1':c-d,
                       key+'_p0':c-a,key+'_p1':d-b,key+'_interact':a+d-b-c})
        np.testing.assert_allclose(c-b,(a-b)+(c-a),atol=1e-9,rtol=0)
    result['reversal']=result['DP_asym']-result['PD_asym']
    result['same_prefix']=(result['DD_asym']+result['PP_asym'])/2
    return result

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
