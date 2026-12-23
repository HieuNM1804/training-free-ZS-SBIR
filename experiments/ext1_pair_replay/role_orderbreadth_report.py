"""Post hoc class dependence of within-image order interventions. No scoring."""
import contextlib,io,json
with contextlib.redirect_stdout(io.StringIO()):
    from experiments.ext1_pair_replay.role_vocaborder_report import O,E,R,A,n,d
import numpy as np
words=set(json.loads((d.parents[2]/'baselines/text601_k8_sum/words.json').read_bytes()))
assert len(words)==601
r=np.load(d/'radial_loss.npz');s=np.load(d/'native_support.npz')
np.testing.assert_array_equal(r['y'],s['g'][s['s']]);np.testing.assert_array_equal(n,np.bincount(r['y']))
inside=np.array([k.lower().replace('_',' ') in words for k in r['names']])
print('exact spelling among public names, no synonym matching',inside.sum(),(~inside).sum())
print('effect / subgroup | n | query delta | class delta | wins | wins both | min over any 20 if full')
for tag,h in [('total',A[-1]-A[0]),('order',R),('names',O),('tokens',E)]:
    for key,mask in [('all',n>0),('in',inside),('out',~inside)]:
        z=h[mask]/n[mask,None]
        print(tag,key,len(z),(h[mask].sum(0)/n[mask].sum()).round(4),z.mean(0).round(4),(z>0).sum(0),(z>0).all(1).sum(),np.sort(z,axis=0)[:20].mean(0).round(4) if len(z)==25 else '-')

# Decode the complete bank only after all retrieval outcomes have been fixed.
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
import gzip
bpe=Path(find_spec('open_clip').origin).parent/'bpe_simple_vocab_16e6.txt.gz'
assert sha256(bpe.read_bytes()).hexdigest()=='924691ac288e54409236115652ad4aa250f48203de50a9e4722a6ecd48d6804a'
ids=Path(__file__).with_name('native_ids.npy')
assert sha256(ids.read_bytes()).hexdigest()=='d2dd8ee0a356e15508aefda8614d0f7ea5b34a4cab2d8b91d4727fcfb7dedb66'
chars=[*range(33,127),*range(161,173),*range(174,256)]
alphabet=list(map(chr,chars+[256+i for i in range(256-len(chars))]))
merges=gzip.decompress(bpe.read_bytes()).decode().splitlines()[1:49152-256-2+1]
symbols=alphabet+[c+'</w>' for c in alphabet]+[''.join(m.split()) for m in merges]
all_native={symbols[k][:-4] for k in np.load(ids)}
vocab=words|all_native
assert len(vocab)==33121
names=np.char.replace(np.char.lower(r['names']),'_',' ')
full=np.array([v in vocab for v in names]);assert not np.any(inside & ~full)
for key,mask in [('added-only',full & ~inside),('absent',~full)]:
    print(key,int(mask.sum()),', '.join(names[mask]))
    if mask.any():
        print('order query delta',np.round(R[mask].sum(0)/n[mask].sum(),4),'wins',(R[mask]>0).sum(0))
for key,x in [('order',R),('total',A[-1]-A[0])]:
    for h in x.T:
        t=np.argsort(h)[-3:];remaining=(h.sum()-h[t].sum())/(n.sum()-n[t].sum())
        print(key,'top3 positive share, remaining delta, median',np.round([h[t].sum()/h.clip(min=0).sum(),remaining,np.median(h/n)],5))
