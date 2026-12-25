"""Separate effects at the feature and retrieval levels. Only valid after scoring."""
from report import load, write, Bootstrap, read, D, np

def audit(m,z):
    assert m['modes'][5:]==['M','Both','K','V','Reverse','Perm','Sketch','Photo']
    bs=Bootstrap(z['class_ids']);h=z['path_data'];p=read(D/'paired.json')
    d=h[:,0,0,0];assert np.all(d>=0)
    def effects(x,weights=None):
        den=bs.total(weights) if weights is not None else None
        f,b,c,k,v,q,g=x[:,[1,5,6,7,8,11,12]].T
        m=dict(sketch=q-f,photo=g-f,photo_minus_sketch=g-q,cross=c-q-g+f,
               no_product=c-f,joint=f-k-v+b,direct=f-c,residual=c-k-v+b,
               v_minus_k=v-k,from_m=f-b)
        np.testing.assert_allclose(m['joint'],m['direct']+m['residual'],atol=1e-11)
        np.testing.assert_allclose(m['no_product'],m['sketch']+m['photo']+m['cross'],atol=1e-11)
        return {key:bs.ci(bs.total(value),den) for key,value in m.items()}
    out=dict(ap=effects(100*z['ap_all'].astype(float)),margin=effects(h[:,5,:,0]),
             shared_margin=effects(h[:,0,:,3],d),shared_fix_pp=effects(100*h[:,0,:,1],d),
             source_margin=effects(h[:,7,:,3]),other_positive_margin=effects(h[:,7,:,4]),
             shared_weight=bs.ci(bs.total(d*100)))
    for name,contrast in [('sketch','Sketch-FP'),('photo','Photo-FP'),('v_minus_k','V-K'),('no_product','Both-FP')]:
        np.testing.assert_allclose(out['ap'][name]['mean'],p[contrast]['ap']['mean'])
    write('effects.json',out)
if __name__=='__main__':audit(*load())
