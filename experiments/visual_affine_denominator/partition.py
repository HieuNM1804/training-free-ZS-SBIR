"""P204 post-scoring paired decomposition on the original query IDs."""
import numpy as np
from report import write

def split(x):
    base,both,norm,add,order,shape=x.T
    z=dict(total=both-base,norm0=norm-base,norm_add=both-add,add0=add-base,add_norm=both-norm,
           shape0=shape-base,shape_order=both-order,order0=order-base,order_shape=both-shape,
           norm_minus_add=norm-add,shape_minus_order=shape-order)
    for k,i,j in [('norm','norm0','norm_add'),('add','add0','add_norm'),('order','order0','order_shape'),
                   ('shape','shape0','shape_order')]:z[k]=(z[i]+z[j])/2
    for k,j in [('norm','add'),('shape','order')]:
        np.testing.assert_allclose(z[k]+z[j],z['total'],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(z[k]-z[j],z[k+'_minus_'+j],rtol=0,atol=1.e-9)
    return z

def assess(meta,z,bs):
    assert meta['modes'][5:17]==['RFP', 'UFP', 'RL', 'UL', 'RNorm', 'UNorm', 'RAdd', 'UAdd', 'ROrder', 'UOrder', 'RShape', 'UShape']
    h=z['path_data'].astype(float)
    arrays=dict(ap=100*z['ap_all'].astype(float),ap200=100*z['ap200'].astype(float),
                hits=z['hits200'].astype(float),deep=100*h[:,3,:,1],margin=h[:,5,:,0],source=100*h[:,7,:,2])
    arrays.update({f:100*z[f].astype(float) for f in meta['fields'][-4:]})
    out={};levels={}
    for name,x in arrays.items():
        a=x[:,5:17:2];b=x[:,6:17:2];f,g,h=split(a),split(b),split(b-a)
        for k in h:np.testing.assert_allclose(h[k],g[k]-f[k],atol=1.e-9,rtol=0)
        out[name]={k:bs.ci(bs.total(v))for k,v in h.items()}
        levels[name]={k:dict(R=bs.ci(bs.total(f[k])),U=bs.ci(bs.total(g[k])))for k in h}
    write('factorial.json',out);write('interaction.json',levels)
    return out
