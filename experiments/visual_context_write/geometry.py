"""Exploratory after locking P114. All contrasts refer to the saved KD evaluator outputs."""
from report import *

def geometry(z,b):
    v=z['path_data'][:,:,0,:]
    origin,other,neg=v[:,:,5],v[:,:,6],v[:,:,7]
    np.testing.assert_allclose(v[:,:,3],origin-other,rtol=0,atol=1e-12)
    np.testing.assert_allclose(v[:,:,4],other-neg,rtol=0,atol=1e-12)
    book={}
    for lab,x in [('source',origin),('positive',other),('negative',neg),('instance_margin',origin-other),('class_margin',other-neg),('ap',z['ap_all'].astype(float)*100)]:
        effects={}
        for k,a,c,d in [('remove_both_paths',5,10,13),('remove_write',6,11,14),('remove_context',7,12,15)]:
            delta=x[:,d]-x[:,1];photo=x[:,a]-x[:,1];sketch=x[:,c]-x[:,1]
            cross=delta-photo-sketch
            terms=dict(sketch=sketch,photo=photo,both=delta,difference=photo-sketch,cross=cross)
            effects[k]={n:b.ci(b.total(y)) for n,y in terms.items()}
        book[lab]=effects
    for op in book['class_margin']:
        for a in book['class_margin'][op]:
            gap=book['positive'][op][a]['mean']-book['negative'][op][a]['mean']
            assert abs(gap-book['class_margin'][op][a]['mean'])<1e-10
    write('geometry.json',book)
if __name__=='__main__':
    m,z=load();geometry(z,Bootstrap(z['class_ids']))
