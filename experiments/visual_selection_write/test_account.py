from path_pairs import *
rng=np.random.default_rng(42)
for i in range(20):
    n=23; x=rng.normal(size=(16,n)).round(1);rel=rng.random(n)>.55;rel[:2]=True,False
    order=np.argsort(-x,axis=1,kind='stable');out=account(x,rel,order)
    for h,k in enumerate(BASES):
        a=order[k].argsort()+1;w=np.array([(u,v) for u in np.where(rel)[0] for v in np.where(~rel)[0] if a[v]<a[u]]).reshape(-1,2)
        u,v=w.T;den=1./(rel.sum()*a[u]);delta=x-x[k];r=order.argsort(1)
        np.testing.assert_allclose(out[h,:,1]-out[h,:,2],(delta[:,u]-delta[:,v])@den,atol=1e-10)
        np.testing.assert_allclose(out[h,:,9],(r[:,u]<r[:,v])@den,atol=1.e-10)
print('60 reference orders pass')
