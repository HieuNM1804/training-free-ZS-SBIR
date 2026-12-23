from pathlib import Path
from hashlib import sha256
import numpy as np
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay';e=d.parent/'fixed-prefix-routing/results'
sha=lambda a:sha256(a.read_bytes()).hexdigest()
assert sha(d/'paired_overlap-plan.md')=='51483dab19fa1edc713adf6337ea08e45203edd6f92e91e5be02aa5e1bcd06a0'
f=np.load(d/'radial.npz');s=f['src'];y=f['y'];R=f['a'][3,:,0].astype(float);b=np.load(e/'explicit-sketchy_1.npz');w=np.load(e/'compare-sketchy_1.npz')
for r in [b,w]:np.testing.assert_array_equal(r['source_id'],s);np.testing.assert_array_equal(r['class_id'],y)
B=b['explicit_b1'][:,0].astype(float);W=w['raw'][:,0].astype(float);i,j=np.load(d/'reciprocal.npz')['pairs'][:,:2].T
assert (s[i]==s[j]).all() and (i<j).all() and len(set(zip(i,j)))==int((np.bincount(s)**2).sum()-len(s))//2==35852
blank=np.load(d/'redraw_sort.npz')['blank']
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
rng=np.random.default_rng(43); order=np.argsort(s,kind='stable')
perm=np.stack([np.lexsort((rng.random(len(s)),s))[order.argsort()] for _ in range(256)])
assert (s[perm]==s).all()
for label,mask in [('all',i<j),('flat',blank[i]==blank[j])]:
 l=i[mask];h=j[mask];c=y[l];wt=1/np.bincount(s[l])[s[l]];print(label,len(l),len(np.unique(s[l])))
 r,b,w=[q[l]-q[h] for q in (R,B,W)];den=np.bincount(c,abs(r)*wt,minlength=25)
 def shared(a,z):return np.maximum(0,np.minimum(np.sign(r)*a,np.sign(r)*z)).clip(max=abs(r))
 def report(tag,v):
    t=np.bincount(c,v*wt,minlength=25);ci=np.quantile(100*(boot@t)/(boot@den),[.025,.975]);print(tag,'%.5f [%.5f,%.5f]'%(100*t.sum()/den.sum(),*ci));return ci[0]
 t=shared(b,w);print('mean abs R, shared in points',100*np.average(abs(r),weights=wt),100*np.average(t,weights=wt))
 report('B1',shared(b,b));report('W0',shared(w,w));print('majority',report('both',t)>50)
 report('opposed or tied',abs(r)*(t==0));report('excess magnitude',(abs(r)-t)*(t>0))
 null=np.zeros_like(t)
 for ix in perm:null+=shared(B[ix[l]]-B[ix[h]],W[ix[l]]-W[ix[h]])/len(perm)
 report('null',null);report('over null',t-null)
