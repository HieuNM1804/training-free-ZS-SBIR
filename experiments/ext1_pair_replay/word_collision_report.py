from pathlib import Path
import numpy as np,hashlib
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(d/'word_collision-plan.md')=='065d9761f46718f7ff1a6122e401051cdd36f122d6b3b4b5fbd4f8b99782ef11'
r=np.load(d/'word_collision.npz');ref=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz');z=np.load(d.parent/'ext1-visual-error-audit/results/zero.npz')
assert r['code']==sha(p.with_name('word_collision.py')) and r['err']<1e-5
assert r['tokens']=='9be56b19c167517729e9445c31ff8a3379ef49d1af52447b86647fb4b82cc8b4'
for key,key0 in [('src','source_id'),('gl','photo_class'),('y','class_id')]:np.testing.assert_array_equal(r[key],z[key0])
y=r['y'];gl=r['gl'];s=r['src'];q=r['qt'];g=r['gt'];cost=r['cost'];flags=r['flags'];base=r['base']
err=abs(r['ap'][:,0].astype(float)-ref['raw'][:,0]);print(sha(d/'word_collision.npz'),r['gpu'],err.max(),err.mean())
assert err.max()<.001 and err.mean()<1e-5
np.testing.assert_allclose(flags.sum(1),cost.sum(1),atol=1e-9);np.testing.assert_allclose(1-cost.sum(1),r['ap'][:,0],atol=1e-6)
w=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def show(key,x,c=y,weight=None):
    if weight is None:weight=np.ones(len(x))
    h=np.bincount(c,weights=100*x*weight);n=np.bincount(c,weights=weight);lo,hi=np.quantile((w@h)/(w@n),[.025,.975]);print(key,'%.6f [%.6f, %.6f] %d/25'%(h.sum()/n.sum(),lo,hi,(h>0).sum()))
show('W0',r['ap'][:,0]);print('loss and exposure',flags.mean(0)*100,base.mean(0)*100)
for i in range(4):show('case '+format(i,'02b'),flags[:,i])
show('10-01',flags[:,2]-flags[:,1]);show('wrong agrees',flags[:,2:].sum(1));show('positive disagrees',flags[:,::2].sum(1))
freq=np.zeros((25,601));np.add.at(freq,(gl,g),1);p=(freq.sum(0)[q]-freq[y,q])/(len(g)-np.bincount(gl)[y]);u=freq/freq.sum(1,keepdims=True);uniform=(u.sum(0)[q]-u[y,q])/24
np.testing.assert_allclose(base[:,2:].sum(1),p,atol=1e-7)
show('uniform classes',uniform);show('uniform images',p);show('weighted by loss',flags[:,2:].sum(1)/np.maximum(1e-20,cost.sum(1)),y,cost.sum(1));show('aggregate loss frequency',p,y,flags[:,2:].sum(1))
a=np.load(d/'gram_common.npz')['x'][2];i,j,_,_=np.load(d/'reciprocal.npz')['pairs'].T
assert (s[i]==s[j]).all()
_,b=np.unique(s,return_inverse=True);n=np.bincount(b)
def profile(x):
    size=x.sum(1);print('zero loss',(size==0).sum());x=x/np.where(size==0,1,size)[:,None]
    h=np.zeros((len(n),25));np.add.at(h,b,x);return x,x-h[b]/n[b,None]
W,U=profile(cost);A,V=profile(a);wt=1/(n[b[i]]*(n[b[i]]-1)/2)
def dot(x,t):return (x*t).sum(1)
same=(dot(W[i],A[i])+dot(W[j],A[j]))/2;swap=(dot(W[i],A[j])+dot(W[j],A[i]))/2
show('same',same,y[i],wt);show('swap',swap,y[i],wt);show('same-swap',same-swap,y[i],wt)
show('permutation incl self', (same-swap)*(n[b[i]]-1)/n[b[i]],y[i],wt)
length=np.sqrt(dot(U,U)*dot(V,V));show('centered cosine',dot(U,V)/np.maximum(length,1e-20),y,(length>0)/n[b])
# Exploratory controls. Keep the same reference word or change it within source.
match=q[i]==q[j];flat=np.load(d/'ink_vote.npz')['x'][:,1,0];ratio=np.load(d/'euclid.npz')['ratio'][:,1]
cs=y[i];delta=same-swap
for key,select in [('same token',match),('different token',~match),('same token and #flat',match&(flat[i]==flat[j])),('different token and #flat',(~match)&(flat[i]==flat[j]))]:
    _,idx=np.unique(s[i[select]],return_inverse=True);mass=1/np.bincount(idx)[idx];c=cs[select]
    print(key,int(select.sum()),len(np.unique(idx)),len(np.unique(c)))
    assert len(np.unique(c))==25
    show(key+' overlap excess',delta[select],c,mass)
    show(key+' W0 gap',abs(cost.sum(1)[i]-cost.sum(1)[j])[select],c,mass)
    show(key+' W0 adverse gap',((cost.sum(1)[i]-cost.sum(1)[j])*np.sign(ratio[i]-ratio[j]))[select],c,mass)
    show(key+' contribution',delta*select,cs,wt)
show('row fraction loss00',flags[:,0]/cost.sum(1),y,cost.sum(1))
show('top mismatch query-source',(q!=g[s]).astype(float))
show('loss if query-source same',cost.sum(1),y,(q==g[s]).astype(float))
show('loss if query-source different',cost.sum(1),y,(q!=g[s]).astype(float))
