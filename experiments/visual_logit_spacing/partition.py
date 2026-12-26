"""P205. Conditional effects of changing radius and relative spacings."""
import numpy as np
from report import write
from path_pairs import MODES

def split(x):
    ref,shift,scale,space,both=x.T
    u=dict(total=both-ref,full=shift-ref,order_given_shape=shift-both,
           space0=space-ref,space1=both-scale,scale0=scale-ref,scale1=both-space,
           scale_minus_space=scale-space,cross=both-scale-space+ref)
    for k in ('scale','space'):
        u[k]=(u[k+'0']+u[k+'1'])/2
    np.testing.assert_allclose(u['scale']+u['space'],u['total'],rtol=0,atol=1e-9)
    np.testing.assert_allclose(u['scale']-u['space'],scale-space,rtol=0,atol=1e-9)
    return u

def assess(meta,z,bs):
    assert meta['modes']==list(MODES)
    h=z['path_data'].astype(float)
    arrays=dict(ap=100*z['ap_all'].astype(float),ap200=100*z['ap200'].astype(float),
        hits=z['hits200'].astype(float),deep=100*h[:,3,:,1],margin=h[:,5,:,0],source=100*h[:,7,:,2],
        shallow=100*h[:,4,:,1],rank=h[:,7,:,0],within_rank=h[:,7,:,1],other=100*h[:,7,:,5])
    arrays.update({f:100*z[f].astype(float) for f in meta['fields'][-4:]})
    out={};sides={}
    stat=lambda x:bs.ci(bs.total(x))
    for name,x in arrays.items():
        a=x[:,5:15:2];b=x[:,6:15:2];p=x[:,[5,15,16,17,18]]
        f,g,j,t=map(split,[a,b,b-a,p])
        for key in j:np.testing.assert_allclose(j[key],g[key]-f[key],atol=1.e-9,rtol=0)
        out[name]={k:stat(v) for k,v in j.items()}
        sides[name]={group:{k:stat(v) for k,v in u.items()} for group,u in [('R',f),('U',g),('photo',t)]}
        sides[name]['symmetric']={'both':stat(x[:,19]-x[:,5]),'cross':stat(x[:,19]+x[:,5]-x[:,7]-x[:,15]),
                                  'photo_minus_sketch':stat(x[:,15]-x[:,7])}
    write('factorial.json',out);write('interaction.json',sides)
    return out,sides
