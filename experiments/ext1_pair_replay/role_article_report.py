"""Two by two text-only intervention controls. IDs and spelling matched without using images."""
from pathlib import Path
from hashlib import sha256
from importlib.util import find_spec
import gzip
import numpy as np
from scipy.stats import rankdata,kendalltau
from scipy.optimize import linear_sum_assignment
p=Path(__file__).resolve();d=p.parents[2]/'docs/results/ext1-pair-replay'
def sha(f):return sha256(f.read_bytes()).hexdigest()
assert sha(d/'role_article-plan.md')=='38a853c6f7167ee4fc0750c94bf134f868214e663c9989ae7dff27af6bf111cb'
r=np.load(d/'role_article.npz');f=np.load(d/'role_prior.npz')
assert r['code']==sha(p.with_name('role_article.py')) and r['rp']==sha(p.with_name('role_prior.py')) and r['err']<1e-5
np.testing.assert_array_equal(f['overlap'],r['same'])
token=Path(find_spec('open_clip').origin).parent/'bpe_simple_vocab_16e6.txt.gz'
assert sha(token)=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
vocab=gzip.decompress(token.read_bytes()).decode().splitlines()
ids=np.load(p.with_name('native_ids.npy'))
lengths=np.array([len(''.join(vocab[i-511].split()))-4 if i>=512 else 1 for i in ids])
positive=r['same']>=0
assert positive.sum()==355
pairs=[]
for l in np.unique(lengths[positive]):
    i=np.where((lengths==l)&positive)[0];j=np.where((lengths==l)&~positive)[0]
    assert len(i)<=len(j)
    a,b=linear_sum_assignment(abs(ids[i,None]-ids[j]))
    pairs.extend(zip(i[a],j[b]))
i,j=np.array(pairs).T;assert len(np.unique(j))==len(i)==355 and (lengths[i]==lengths[j]).all()
print('GPU',r['gpu'],'hashes',r['code'],sha(d/'role_article.npz'),'truncation error',r['err'])
print('ID distances',np.quantile(abs(ids[i]-ids[j]),[0,.5,.9,1]))
v=r['v'];assert v.shape==(6,len(ids),2)
def auc(t,yes):
    n=yes.sum()
    return (rankdata(t)[yes].mean()-(n+1)/2)/(len(t)-n)
print('D repro max err',abs(v[0,:,0]-f['Dprior']).max())
np.testing.assert_allclose(v[0,:,0],f['Dprior'],atol=.0001,rtol=0)
for h,key in enumerate(['leave-one','disjoint']):
    scores=v[:,:,h];reference=scores[0]
    for t,name in zip(scores,['D','Dswap','medium-a','medium-the','article-drawing','article-photo']):
        paired=(np.sign(t[i]-t[j])+1)*.5
        rho=np.corrcoef(rankdata(reference),rankdata(t))[0,1];tau=kendalltau(reference,t).statistic
        print(key,name,'AUC/matched AUC/pair-win/rho/disagreement','%.5f %.5f %.5f %.5f %.5f'%(auc(t,positive),auc(t[np.r_[i,j]],positive[np.r_[i,j]]),paired.mean(),rho,(1-tau)*.5))
print('article-only both >.9 matched',all(auc(t[np.r_[i,j]],positive[np.r_[i,j]])>.9 for t in v[-2:,:,1]))
