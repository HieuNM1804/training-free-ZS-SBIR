"""Finite-prefix validation using independent per-class sums and paired rank counts."""
from partial import *
ref=read(D/'triage.json');counts=np.random.default_rng(42).multinomial(25,[1/25]*25,size=10000);y=b['class_ids']
assert (y[N:]==24).all();assert np.array_equal(b['joint'][:N].sum((1,2,3)),z['joint'].sum((1,2,3)))
result={}
for group,sub in [('hard',g),('all',np.ones_like(g))]:
    keep=sub[:N];target=result[group]={};missing=sub[N:].sum()
    for j in (5,13,11,4):
        key='U9-'+m[j];v=z['pair_changes'][:,c['pairs'].index([6,j])].astype(np.int64)
        np.testing.assert_array_equal(v[:,4]-v[:,5],z['hits200'][:,6].astype(int)-z['hits200'][:,j])
        row=target[key]=dict(zip(c['pair_fields'],v[keep].sum(0)))
        if j==4:print(group,key,row);continue
        for label,x in [('source',auc),('other',other),('ap',a),('hits',z['hits200'].astype(float)),('fix',100*h[:,3,:,1])]:
            limit=200 if label=='hits' else 100
            a0=(x[:,6]-x[:,j])*keep;mass=keep*(h[:,3,0,0] if label=='fix' else np.ones(N));assert np.all(np.abs(a0)<=mass*limit+1e-6)
            num=counts@np.bincount(y[:N],weights=a0);den=counts@np.bincount(y[:N],weights=mass);extra=counts[:,24]*missing
            compute=lambda s:np.percentile((num+s*limit*extra)/(den+extra),2.5)
            np.testing.assert_allclose([compute(-1),compute(1)],ref[group+'-'+key][label]['lower_endpoint'],rtol=0,atol=1.e-8)
write('result.json',dict(partial_N=N,transitions=result,checked_endpoints=60))
