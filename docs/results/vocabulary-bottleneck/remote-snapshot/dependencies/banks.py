"""Frozen published controls; no proposed method or learned parameters."""
import torch
from torch.nn.functional import normalize

def contexts(gallery,bank):
    ids=(gallery@bank.T).topk(4,dim=1).indices
    b=torch.zeros(len(gallery),len(bank),device=gallery.device);b.scatter_(1,ids,1)
    c=b.T@b/b.sum(0).clamp_min(1)[:,None];c.fill_diagonal_(0)
    values,ids=c.topk(4,dim=1)
    return [i[v>.2].tolist() for i,v in zip(ids,values)]

def encode(model,tokenizer,lines):
    ids=tokenizer(lines).cuda()
    return torch.cat([normalize(model.encode_text(x).float(),dim=1) for x in ids.split(256)])

def build_banks(model,tokenizer,words,gallery,native,descriptors,sentence):
    context=contexts(gallery,native['photo']);banks={'native':native,'waffle':{},'dualprompt':{}}
    for role,prefix in [('drawing','a drawing of a '),('photo','a photo of the ')]:
        lines=[sentence(prefix,w,d) for w in words for d in descriptors]
        banks['waffle'][role]=encode(model,tokenizer,lines).reshape(len(words),len(descriptors),512).mean(1)
        lines=[]
        for i,indices in enumerate(context):
            indices=list(indices)
            while True:
                text=prefix+words[i]
                if indices:text+=' often including '+', '.join('a '+words[j] for j in indices)
                text+='.'
                try:tokenizer([text]);break
                except AssertionError:
                    assert indices;indices.pop()
            lines.append(text)
        banks['dualprompt'][role]=(native[role]+encode(model,tokenizer,lines))/2
    return banks,context

def neighbors(g):
    ids=[]
    for lo in range(0,len(g),512):
        hi=min(lo+512,len(g));a=g[lo:hi]@g.T
        a[torch.arange(hi-lo,device=g.device),torch.arange(lo,hi,device=g.device)]=-torch.inf
        ids.append(a.topk(256,dim=1).indices[:,:64])
    out=torch.cat(ids)
    assert not (out==torch.arange(len(g),device=g.device)[:,None]).any()
    return out

def donor_mean(p,ids):
    return torch.cat([p[i].mean(1) for i in ids.split(128)])
