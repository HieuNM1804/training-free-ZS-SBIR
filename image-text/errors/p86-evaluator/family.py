"""Descriptive class-block simultaneous intervals; no test-set prompt fitting."""
import numpy as np

def family(delta,labels):
    assert delta.shape[0]==len(labels)==14179 and np.isfinite(delta).all()
    assert set(labels)==set(range(25))
    sums=np.stack([delta[labels==i].sum(0,dtype=float) for i in range(25)])
    size=np.bincount(labels)[:,None]
    draws=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000)
    point=sums.sum(0)/len(labels)
    boot=(draws@sums)/(draws@size)
    half=np.quantile(np.abs(boot-point).max(axis=1),.95)
    loo=(sums.sum(0)-sums)/(len(labels)-size)
    return np.column_stack([point,*np.quantile(boot,[.025,.975],axis=0),point-half,point+half,loo.min(0),loo.max(0),(sums>0).sum(0)])

def analyze(ap,y,queries,photos):
    assert ap.shape==(len(y),queries,photos)
    a=100*ap.astype(float)
    allpairs=(a-a[:,:1,:1]).reshape(len(y),-1)
    mainQ=(a-a[:,:1,:]).mean(2)
    mainP=(a-a[:,:,:1]).mean(1)
    interaction=(a-a[:,:1,:]-a[:,:,:1]+a[:,:1,:1]).reshape(len(y),-1)
    return {k:family(v,y) for k,v in dict(allpairs=allpairs,query=mainQ,photo=mainP,interaction=interaction).items()}
if __name__=='__main__':
    import sys
    z=np.load(sys.argv[1],allow_pickle=False)
    ids=[i for i,m in enumerate(z['modes']) if m.startswith('Z:')]
    assert len(ids)==16 and z['modes'][ids[0]]=='Z:short:short'
    for name,table in analyze(z['ap_all'][:,ids].reshape(-1,4,4),z['class_ids'],4,4).items():
        print(name,table.round(4))
