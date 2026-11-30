"""Fixed target-name banks under the user-authorized input protocol."""
import torch
from torch.nn.functional import normalize

def canon(s):
    return ' '.join(s.lower().replace('_',' ').replace('-',' ').split())

def build(model,tokenizer,words,classes,public,native):
    lookup={canon(w):i for i,w in enumerate(words)};assert len(lookup)==len(words)
    names=[canon(c) for c in classes];assert len(set(names))==len(names)
    missing=[n for n in names if n not in lookup]
    pool=sorted({canon(w) for w in public}-set(lookup)-set(names))
    order=torch.randperm(len(pool),generator=torch.Generator().manual_seed(137)).tolist()
    random=[pool[i] for i in order[:len(missing)]]
    result={name:{} for name in ('baseline','augmented','closed','random_augmented')}
    for role,prefix in [('drawing','a drawing of a '),('photo','a photo of the ')]:
        extra=missing+random
        if extra:
            tokens=tokenizer([prefix+n+'.' for n in extra]).cuda()
            encoded=normalize(model.encode_text(tokens).float(),dim=1)
        else:encoded=torch.empty(0,512,device='cuda')
        union=torch.cat((native[role],encoded[:len(missing)]))
        ids=[lookup[n] if n in lookup else len(words)+missing.index(n) for n in names]
        result['baseline'][role]=native[role]
        result['augmented'][role]=union
        result['closed'][role]=union[ids]
        result['random_augmented'][role]=torch.cat((native[role],encoded[len(missing):]))
    return result,dict(class_names=names,missing=missing,random_additions=random,
        original_count=len(words),additional_information='target category names; explicitly authorized; no instance labels in scoring')
