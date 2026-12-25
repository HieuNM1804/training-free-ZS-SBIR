"""P199 post hoc paired analysis of already executed interventions."""
from report import Bootstrap, load, np, write
meta,z=load()
bs=Bootstrap(z['class_ids'])
f,b,q,p=[meta['modes'].index(x)for x in ['FP','Balance','Sketch','Photo']]
assert (f,b,q,p)==(1,6,11,12)
rng=np.random.default_rng(42)
x=rng.normal(size=(128,64));x/=np.linalg.norm(x,axis=1,keepdims=True)
r=rng.normal(size=(64,64));g=r@r.T
u=x@g;v=u/np.linalg.norm(u,axis=1,keepdims=True)
np.testing.assert_allclose(v@x.T*np.linalg.norm(u,axis=1)[:,None],x@v.T*np.linalg.norm(u,axis=1),atol=1e-10,rtol=0)
np.testing.assert_array_equal(np.argsort(v@x.T,axis=1),np.argsort(x@u.T,axis=1))
out={}
for k in ['ap_all','ap200','hits200',*meta['fields'][-4:],'correct_pairs']:
    if k=='correct_pairs':
        a=np.zeros_like(z['ap_all'],dtype=float)
        for i in [q,p,b]:
            m=z['pair_changes'][:,meta['pairs'].index([i,f])].astype(float)
            a[:,i]=m[:,0]-m[:,1]
    else:a=z[k].astype(float)*(1 if k=='hits200' else 100)
    j=a[:,q]+a[:,p]-a[:,b]-a[:,f]
    out[k]={name:bs.ci(bs.total(x))for name,x in [('overlap',j),('denominator',a[:,p]-a[:,q])]}
    print(k,[(v['mean'],v['ci95'].tolist(),v['up'])for v in out[k].values()])
write('normalization.json',out)
