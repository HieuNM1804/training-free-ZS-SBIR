from test import *
res={}
for j,k in enumerate(['cos','hit']):
 d=allq['G'][j]/a['counts'][g]-allq['B'][j];u=np.stack([d[:,g==i].mean(1) for i in range(25)],1)*[1,100][j];res[k]={m:ci(x) for m,x in zip(modes,u)};res[k]['Qfix-NP']=ci(u[4]-u[3]);print('role',k,res[k]['Qfix-NP'])
f=D/'roles.json';buf=json.dumps(res,indent=2).encode();assert not f.exists() or f.read_bytes()==buf;f.write_bytes(buf)
for k in range(27):
 r=np.random.default_rng(k);x=r.normal(size=(29,13));i=r.integers(0,13,29);n=np.bincount(i,minlength=13);p=x[np.arange(29),i];v=(29*p.sum()-x.sum(0)@n)/(29**2-n@n);w=(p[:,None]-x[:,i])[i[:,None]!=i[None,:]].mean();np.testing.assert_allclose(v,w,atol=1e-13)
