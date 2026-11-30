"""Fixed public DCLIP descriptors; never consult benchmark class names."""
import json
import torch

def canon(s):
    return ' '.join(s.lower().replace('_',' ').split())

def descriptor_sentence(d):
    # Preserve the original author's prefix checks, including startswith('a').
    if d.startswith('a') or d.startswith('an'):
        return 'which is '+d
    if d.startswith(('has','often','typically','may','can')):
        return 'which '+d
    if d.startswith('used'):
        return 'which is '+d
    return 'which has '+d

def groups(words,corpus):
    public=json.loads(corpus.read_text())
    lookup={canon(k):v for k,v in public.items()}
    assert len(lookup)==len(public)
    own=[lookup.get(canon(w),[]) for w in words]
    matched=[i for i,x in enumerate(own) if x]
    perm=torch.randperm(len(matched),generator=torch.Generator().manual_seed(137)).tolist()
    other=[list(x) for x in own]
    for i,j in zip(matched,perm):other[i]=own[matched[j]]
    return own,other,matched,perm

def phrase(role,w,d):
    stem=('a drawing of a ' if role=='drawing' else 'a photo of the ')+w
    return stem+(', '+descriptor_sentence(d).rstrip('.') if d else '')+'.'
