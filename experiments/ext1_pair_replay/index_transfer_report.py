from pathlib import Path
import hashlib,numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
assert hashlib.sha256((d/'index_transfer-plan.md').read_bytes()).hexdigest()=='167bb5374d678546af68572c013ce1f2422a64fee85d4be8655918cdd3cbcee6'
x=np.load(d/'single_ray.npz')['x']*100;c=np.load(d/'word_collision.npz');y=c['y'];s=c['src'];f=x[:,196];valid=np.bincount(s)[s]>1;print('support',valid.sum(),(~valid).sum());N=np.bincount(y[valid],minlength=25);I=np.arange(len(y))
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,v):
 t=np.bincount(y[valid],v[valid],minlength=25);ci=np.quantile((w@t)/(w@N),[.025,.975]);print(key,'%.6f [%.6f %.6f] %d/25'%(v[valid].mean(),*ci,(t>0).sum()))
for k in [0,49]:
 print('prefix' if k==0 else 'patch');m=x[:,k:k+49];ap=x[:,98+k:147+k];j=ap.argmax(1);r=m.argmax(1)
 def total(c):
    t=np.zeros((c.max()+1,49),dtype=np.int64);np.add.at(t,(c,j),1);return t[c]
 h=total(s);a=total(y);g=np.bincount(j,minlength=49);q=np.eye(49,dtype=int)[j];ls=[h-q,a-h,g-a];assert all((t>=0).all() and t.sum(1)[valid].min()>0 for t in ls)
 A,B,C=[(ap*t).sum(1)/np.maximum(t.sum(1),1) for t in ls];print('ties',((ap==ap.max(1)[:,None]).sum(1)>1).sum())
 for lab,v in [('within',A),('class',B),('other',C),('within-class',A-B),('class-other',B-C),('within-F',A-f),('oracle-within',ap.max(1)-A),('rescued at maxAP',m[I,j]),('remainder at maxAP',ap[I,j]-f-m[I,j]),('remainder at maxfix',ap[I,r]-f-m[I,r])]:show(lab,v)
 for i in [0,238,9238,9594]:
    if not valid[i]:continue
    np.testing.assert_allclose(A[i],ap[i,j[(s==s[i])&(I!=i)]].mean())
