"""Paired analysis. No access from the retrieval worker."""
from report import np,write

def partition(x):
    g=x[:,6:21:2]-x[:,5:21:2]
    t=x[:,24]-x[:,23];h=x[:,22]-x[:,21]
    v=dict(total=t-g[:,0],sketch_FP=g[:,7]-g[:,0],sketch_Route=t-h,
           photo_FP=h-g[:,0],photo_Route=t-g[:,7])
    v['sketch']=(v['sketch_FP']+v['sketch_Route'])/2
    v['photo']=(v['photo_FP']+v['photo_Route'])/2
    v['side_difference']=v['sketch']-v['photo']
    v['cross']=v['sketch_Route']-v['sketch_FP']
    for bit,k in [(1,'bias'),(2,'cls'),(4,'mlp')]:
        ids=[j for j in range(8) if not j&bit]
        v[k]=0.
        for j in ids:
            d=g[:,j+bit]-g[:,j]
            v[k+str(j)]=d
            v[k]=v[k]+d/(6 if j.bit_count()==1 else 3)
    v['cls_advantage']=v['cls']-v['bias']-v['mlp']
    np.testing.assert_allclose(v['total'],v['sketch']+v['photo'],atol=1e-10,rtol=0)
    np.testing.assert_allclose(v['sketch_FP'],v['cls']+v['bias']+v['mlp'],atol=1e-10,rtol=0)
    return v

def assess(meta,z,bs):
    a=z['ap_all'].astype(float)*100;h=z['path_data'].astype(float)
    arrays=dict(ap=a,ap200=z['ap200'].astype(float)*100,hits=z['hits200'].astype(float),
          margin=h[:,5,:,0],deep=100*h[:,3,:,1],source=100*h[:,7,:,2])
    for key in meta['fields'][-4:]:arrays[key]=100*z[key].astype(float)
    results={k:{s:bs.ci(bs.total(y)) for s,y in partition(x).items()}for k,x in arrays.items()}
    write('factorial.json',results)
    return results
