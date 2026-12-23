from pathlib import Path
import hashlib,numpy as np
d=Path(__file__).resolve().parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'ink_gate.npz').read_bytes()).hexdigest()=='cd30d724fb17f98eb4469e439aad8a391da84df6f22db4697e279d338e6110e5'
x=np.load(d/'ink_gate.npz')['x'].astype(float);q=np.load(d/'flat_label.npz');c=q['cls'];cent=np.load(d/'cross_reader.npz')['FF_S'][:,0].astype(float)
y=np.load(d/'euclid.npz')['ratio'][:,1];a,b,_,_=np.load(d/'reciprocal.npz')['pairs'].T
T,P,B,U,G,V,H,O,E=np.moveaxis(x,-1,0);J=G-H
np.testing.assert_allclose(J,V-U,atol=2e-6);np.testing.assert_allclose(J+U+H+P+B,T,atol=2e-6)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def report(tag,arr,labels,weights):
    z=np.bincount(labels,weights=arr*weights);n=np.bincount(labels,weights=weights)
    print(tag,'%.6f [%.6f, %.6f] positive %d/25'%(z.sum()/n.sum(),*np.percentile((w@z)/(w@n),[2.5,97.5]),(z>0).sum()))
for k in (0,1):
    for nm,v in [('all',T),('J',J),('rest',T-J),('input',U),('gate',H),('bias',B),('paper',P)]:
        z=v[:,:,k].sum(1);report(str(k)+' '+nm,z,c,np.ones_like(z))
        if k==0:
            _,idx=np.unique(q['ids'][a],return_inverse=True);r=1/np.bincount(idx)[idx]
            report('paired '+nm,np.sign(y[a]-y[b])*(z[a]-z[b]),c[a],r)
            report('centered AP '+nm,100*np.sign(z[a]-z[b])*(cent[a]-cent[b]),c[a],r)
