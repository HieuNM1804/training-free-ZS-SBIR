"""WaffleCLIP-style random descriptors, restricted to the approved vocabulary."""
import json,re
import numpy as np
import torch
from tokenizers.models import BPE

def descriptor_sets(names,seed=42,count=15):
    rng=np.random.RandomState(seed)
    pool=sorted(set(re.findall('[a-z]+',' '.join(names))))
    parts=[n.split() for n in names]
    nw=max(1,int(np.round(np.mean([len(p) for p in parts]))))
    length=int(np.round(np.mean([np.mean([len(w) for w in p]) for p in parts])))
    pool=[w[:length] for w in pool]
    alphabet=sorted(set(''.join(pool)))
    spaces=int(np.round(np.mean([n.count(' ') for n in names])))+1
    chars=int(np.ceil(np.mean([max(map(len,p)) for p in parts])))
    chars+=spaces-chars%spaces
    words=[];noise=[]
    for _ in range(count):
        words.append(' '.join(rng.choice(pool,nw,replace=True)))
        noise.append(', '.join(''.join(rng.choice(alphabet,chars//spaces,replace=True)) for _ in range(spaces)))
    return {'words':words,'characters':noise,'waffle':[x for pair in zip(words,noise) for x in pair]}

def sentence(prefix,name,descriptor=None):
    if descriptor is None:return prefix+name+'.'
    if descriptor.startswith(('a','an','used')):connector='which is '
    elif descriptor.startswith(('has','often','typically','may','can')):connector='which '
    else:connector='which has '
    return prefix+name+', '+connector+descriptor+'.'

class OfflineTokenizer:
    def __init__(self,root):
        vocab=json.loads((root/'vocab.json').read_text())
        merges=[tuple(s.split()) for s in (root/'merges.txt').read_text().splitlines()[1:] if s]
        self.bpe=BPE(vocab,merges,end_of_word_suffix='</w>')

    def __call__(self,texts):
        ids=torch.zeros(len(texts),77,dtype=torch.long)
        for i,text in enumerate(texts):
            assert text.isascii()
            words=re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\sa-z0-9]+",text.lower())
            seq=[49406]+[t.id for w in words for t in self.bpe.tokenize(w)]+[49407]
            assert len(seq)<=77,(text,len(seq))
            ids[i,:len(seq)]=torch.tensor(seq)
        return ids
