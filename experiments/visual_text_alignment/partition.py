"""P206. Contrast a matched vocabulary with a common orthogonal control."""
import numpy as np
from path_pairs import MODES

def split(x):
    t=x.T
    full,null,order,profile=t[8:12]
    d=dict(total=full-null,order0=order-null,order1=full-profile,profile0=profile-null,
           profile1=full-order,order_minus_profile=order-profile,cross=full+null-order-profile,
           real_visual=full-t[7],null_visual=null-t[7],joint=full+null-t[16]-t[17])
    for k in ('order','profile'):
        d[k]=(d[k+'0']+d[k+'1'])/2
    np.testing.assert_allclose(d['order']+d['profile'],d['total'],atol=1e-9,rtol=0)
    np.testing.assert_allclose(d['order']-d['profile'],d['order_minus_profile'],atol=1e-9,rtol=0)
    for key,base,end,i,j in [('order1',profile,full,12,13),('order0',null,order,18,19),
                             ('profile1',order,full,14,15),('both',null,full,16,17)]:
        d[key+'_q']=end-t[j];d[key+'_p']=end-t[i];d[key+'_interact']=end+base-t[i]-t[j]
    return d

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
