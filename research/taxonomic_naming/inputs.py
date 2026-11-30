from pathlib import Path
import sys,json
import torch
from nltk.corpus import wordnet as wn
P=Path('/kaggle/working/clip-rank')
sys.path[:0]=[str(P/'contour-occupancy'),str(P/'finch-group-diagnosis')]
import data
from hierarchy import means

def group_labels(labels,groups):
    out=[];purity=[]
    for i in range(int(groups.max())+1):
        counts=torch.bincount(labels[groups==i]);n=int(counts.argmax())
        out.append(n);purity.append(float(counts[n]/counts.sum()))
    return torch.tensor(out),torch.tensor(purity)

def nominate(x,bank,groups,words):
    from collections import Counter
    top=[]
    for b in x.split(512):
        z=b.cuda()@bank.T
        if z.ndim==3:z=z.mean(1)
        top.append(z.topk(5,dim=1).indices.cpu())
    top=torch.cat(top)
    ids=[Counter(top[groups==i].flatten().tolist()).most_common(1)[0][0] for i in range(int(groups.max())+1)]
    names=[words[i] for i in ids]
    senses=[wn.synsets(n.replace(' ','_'),pos=wn.NOUN) for n in names]
    return torch.tensor(ids),names,[s[0] if s else None for s in senses]

def load(split):
    classes=json.loads((P/'sketchy/classes.json').read_text())[split]
    data.CACHE=P/('tuberlin' if split=='tuberlin' else 'sketchy')
    _,ql,q=data.load('sketch',classes);_,gl,g=data.load('photo',classes)
    partitions=torch.load(P/'coupled-tree-inference-control'/(split+'.pt'),weights_only=True)['partitions']['independent']
    return q,ql,g,gl,partitions