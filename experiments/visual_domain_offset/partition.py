"""P207. Beta effects by readout with paired class uncertainty."""
import numpy as np
from path_pairs import MODES

def split(x):
    out={};t=x.T
    for key,i,j,k,l in [('route',8,9,10,11),('native',12,0,14,13),('words',16,15,18,17)]:
        a,b,c,d=t[[i,j,k,l]]
        for name,y in dict(drop_q=a-b,keep_p=a-c,reverse=a-d,drop_q_no_p=c-d,
                           keep_p_with_q=b-d,cross=a-b-c+d).items():
            out[key+'_'+name]=y
    out.update(visual=t[7]-t[0],words=t[15]-t[0],visual_given_words=t[8]-t[15],
               words_given_visual=t[8]-t[7],interaction=t[8]+t[0]-t[15]-t[7],
               matched_beta=t[8]-t[16],native_text_offset=t[16]-t[15]-t[12]+t[0])
    return out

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
