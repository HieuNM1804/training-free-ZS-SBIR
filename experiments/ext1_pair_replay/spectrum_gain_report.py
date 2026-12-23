from pathlib import Path
import hashlib, numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
def check(path,sha):
    f=d/path
    assert hashlib.sha256(f.read_bytes()).hexdigest()==sha
    return f
check('repeat_gain-plan.md','929c5703ecdb086cdb9615c66d38c20e70be7bef610d4a200d6560999588ac91')
z=np.load(check('../ext1-visual-error-audit/results/zero.npz','bb898f2417ad7ce4c6280feb3076d4a5fe6ccbe8a32eaca40ef6af22d0f639e1'))
y=z['class_id'];src=z['source_id'];s,ii,idx,n=np.unique(src,return_index=True,return_inverse=True,return_counts=True);k=y[ii];assert np.array_equal(k[idx],y)
A,e,g=np.load(check('root_rank.npz','4002654201a1dd71bcba2ef414023d53851d7990070f3696ad32a00cc2cb2d41'))['x'][:,:,0].astype(float).T
m,a=np.load(check('route_rank.npz','d888676dee67da1d2608707a1bdcdcefa7b874005ed47417d938d6e47a5aac61'))['x'][[1,4],:,0].astype(float)
assert abs(a-z['ap_p'][:,0]).max()<1e-6
W=np.vstack([np.ones(25),np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)])

check('spectrum_gain-plan.md','5c9ec69dee2de56fde5b369c730ed4664f2c7861691886d37a338abda44cda41')
E=1-np.load(d/'root_rank.npz')['eig'][:,1]**2
assert (E>0).all() and (E<1).all()
H=np.stack([E,A-g,A-e,A,g,e,abs(A-g),abs(A-e)])
rows=[];num=0
for l in range(len(s)):
    ids=np.where(idx==l)[0]
    if len(ids)<2:continue
    i,j=np.triu_indices(len(ids),1);v=H[:,ids[i]]-H[:,ids[j]]
    assert (v[0]!=0).all();v*=np.sign(v[0]);num+=len(i)
    rows.append(np.r_[v.mean(1),.5+.5*np.sign(v[1:3]).mean(1)])
print('pairs',num,'sources',len(rows));assert len(rows)==2499
cl=k[n>1];C=np.array([np.bincount(cl,weights=t)/np.bincount(cl) for t in np.array(rows).T]);T=C@W.T*4
np.testing.assert_allclose(T[1],T[3]-T[4],atol=1e-10);np.testing.assert_allclose(T[2],T[3]-T[5],atol=1e-10)
for name,t in zip(['energy','A-g','A-e','A','g','e','abs(A-g)','abs(A-e)','concordance A-g','concordance A-e'],T):
    print(name,*np.round([t[0],*np.quantile(t[1:],[.025,.975])],5))
