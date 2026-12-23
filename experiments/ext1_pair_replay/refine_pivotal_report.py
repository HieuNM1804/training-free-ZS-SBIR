"""Post hoc attribution only. Decode class names after reading both locked counterfactuals."""
from pathlib import Path
from hashlib import sha256
from importlib.util import find_spec
import numpy as np
import json,gzip

p=Path(__file__).resolve()
d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'refine_pivotal-plan.md')=='723f9afc3fc942586090f23c903ac5bb42214a64ec6e7b0dd4637825847dc03c'
r=np.load(d/'native_support.npz');f=np.load(d/'refine_pivotal.npz')
b=np.load(d.parent/'fixed-prefix-routing/results/compare-sketchy_1.npz')
assert f['code']==sha(p.with_name('refine_pivotal.py')) and f['ref']==sha(d/'native_support.npz')
assert f['ev']==r['ev'] and f['rm']==sha(p.with_name('refine_measure.py'))
assert f['nt']==sha(p.with_name('native_ties.py')) and f['mx']<1.e-5
x=f['x'].astype(float);i=f['idx'];share=f['share'].astype(float)
assert x.shape==(14179,3,2) and i.shape==share.shape==(14179,2)
assert np.isfinite(x).all() and i.min()>=0 and i.max()<33121 and share.min()>=0
assert (i[:,0]!=i[:,1]).all() and (share[:,0]>=share[:,1]).all() and share.sum(1).max()<=1.00001
np.testing.assert_allclose(x[:,0],np.load(d/'refine_measure.npz')['x'][:,:2],atol=1e-6,rtol=0)
print(f['gpu'],f['code'],sha(d/'refine_pivotal.npz'))
print('AP P100 full, first withheld, second withheld',np.round(100*x.mean(0),5))
print('share mean / median',np.round(100*share.mean(0),4),np.round(100*np.median(share,axis=0),4))
# This step only annotates already saved contributions.
words=p.parents[2]/'baselines/text601_k8_sum/words.json'
assert sha(words)=='040a40ea2822acfdc9a6d7af26203bf0c12677df1c362f74e518ecdd1bc52fd3'
old=json.loads(words.read_bytes())
bpe=Path(find_spec('open_clip').origin).parent/'bpe_simple_vocab_16e6.txt.gz'
assert sha(bpe)=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
chars=[*range(33,127),*range(161,173),*range(174,256)]
alphabet=list(map(chr,chars+[256+i for i in range(256-len(chars))]))
merges=gzip.decompress(bpe.read_bytes()).decode().splitlines()[1:49152-256-2+1]
symbols=alphabet+[c+'</w>' for c in alphabet]+[''.join(m.split()) for m in merges]
ids=p.with_name('native_ids.npy');assert r['ids']==sha(ids)
all_native=[symbols[k][:-4] for k in np.load(ids)]
known=set(old);vocab=np.array(old+[k for k in all_native if k not in known])
assert len(vocab)==len(set(vocab))==33121
y=r['g'][r['s']];np.testing.assert_array_equal(y,b['class_id'])
names=np.load(d/'radial_loss.npz')['names'];words=np.char.replace(names,'_',' ')
match=vocab[i[:,0]]==words[y];new=i[:,0]>=601
delta=x[:,0,0]-b['product'][:,0]
first=x[:,0,0]-x[:,1,0];second=x[:,0,0]-x[:,2,0]
boot=np.random.default_rng(42).multinomial(25,np.full(25,.04),5000)
def stat(key,z):
    t=np.bincount(y,z);n=np.bincount(y)
    a=100*t.sum()/n.sum();lo,hi=np.quantile(100*(boot@t)/(boot@n),[.025,.975])
    print(key,'%.5f [%.5f, %.5f] %d/25'%(a,lo,hi,sum(t>0)))
stat('first',first);stat('second',second);stat('first - second',first-second)
stat('delta product',delta)
for scope,mask in [('exact extra',match&new),('exact old',match&~new),('other extra',~match&new),('other old',~match&~new)]:
    print('group',scope,'n',mask.sum(),'classes',len(np.unique(y[mask])))
    stat('contribution to delta',delta*mask);stat('first contribution',first*mask)
stat('delta if exact extra contribution withheld',delta-first*(match&new))
stat('delta on other queries weighted on full dataset',delta*~(match&new))
print('class, literal name available, leading coordinate, coverage %, exact %, delta vs product, AP loss withholding #1 / #2')
def mean(v):return 100*np.mean(v)
for j,cl in enumerate(names):
    m=y==j;top=np.bincount(i[m,0]).argmax()
    kind='O' if words[j] in known else ('N' if words[j] in vocab else 'none')
    print(cl,kind,vocab[top],' '.join('%.3f'%mean(a[m]) for a in [i[:,0]==top,match,delta,first,second]))

