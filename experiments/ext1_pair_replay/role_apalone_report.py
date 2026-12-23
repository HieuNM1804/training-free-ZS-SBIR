from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
a=np.load(d/'role_apalone.npz');x=a['rows'];n=a['n'];ref=np.load(d/'role_apmatch.npz')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(p.with_name('role_apalone.py'))==a['code']
for k in ['pref','rm','ev','ck','ref','n','ap']:np.testing.assert_array_equal(a[k],ref[k])
np.testing.assert_allclose(x[:,:,:,:,:4],ref['rows'],rtol=0,atol=1e-8)
np.testing.assert_allclose(x[...,7:10].sum(-1),x[...,0],atol=1e-8)
np.testing.assert_allclose(x[...,6]+x[...,11],x[...,0],atol=1e-8)
assert x.shape==(3,2,25,2,12) and (x[...,1:4]<=x[...,4:7]+x[...,9,None]+1e-7).all()
print(a['gpu'],sha(d/'role_apalone.npz'),a['ap'])
w=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])
for name,z in zip(['R','z','logz'],x):
 for side,mat in [('all',z[:,:,0]),('first200',z[:,:,1])]:
    M=w@mat.mean(0);M*=100/M[:,:1]
    v=np.column_stack((M[:,1],M[:,4],M[:,1]-M[:,4],M[:,11],M[:,7:11]))
    print(name,side,'pair negative-alone pair-minus-alone alt-q negative zero positive ties',' '.join('%.5f [%.5f,%.5f]'%tuple(h) for h in np.vstack([v[0],np.quantile(v[1:],[.025,.975],axis=0)]).T))
