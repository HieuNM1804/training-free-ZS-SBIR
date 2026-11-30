from pathlib import Path
from collections import deque
import json,hashlib,ast
import torch
from nltk.corpus import wordnet as wn
P=Path('/kaggle/working/clip-rank')

def mapping(words,parents):
    lookup={w:i for i,w in enumerate(parents)};synparents={}
    for i,w in enumerate(parents):
        ss=wn.synsets(w.replace(' ','_'),pos=wn.NOUN)
        if ss:synparents.setdefault(ss[0],[]).append(i)
    ids=[];groups=[]
    for j,w in enumerate(words):
        if w in lookup:k=lookup[w]
        else:
            ss=wn.synsets(w.replace(' ','_'),pos=wn.NOUN)
            if not ss:continue
            pending=deque([(ss[0],0)]);seen=set();candidates=[];distance=None
            while pending:
                node,depth=pending.popleft()
                if node in seen:continue
                seen.add(node)
                if distance is not None and depth>distance:break
                if node in synparents:
                    distance=depth;candidates.extend(synparents[node])
                pending.extend((a,depth+1) for a in node.hypernyms()+node.instance_hypernyms())
            if not candidates:continue
            k=min(candidates,key=lambda i:parents[i])
        ids.append(j);groups.append(k)
    assert set(groups)==set(range(len(parents)))
    raw=json.dumps(dict(words=[words[i] for i in ids],groups=groups),sort_keys=True).encode()
    return torch.tensor(ids),torch.tensor(groups),dict(children=len(ids),counts=torch.bincount(torch.tensor(groups)).tolist(),map_sha256=hashlib.sha256(raw).hexdigest(),map=json.loads(raw))

def aggregate(child,groups,parent,kind):
    maximum=torch.full_like(parent,-float('inf'))
    maximum.scatter_reduce_(1,groups[None].expand(len(child),-1),child,reduce='amax')
    assert torch.isfinite(maximum).all()
    return (maximum+parent if kind=='chils' else maximum).softmax(-1)

def verify():
    source=Path(__file__).with_name('author_zshot.py').read_text()
    fn=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='conf_pred')
    env=dict(torch=torch,F=torch.nn.functional)
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'<archived-author-conf-pred>','exec'),env)
    generator=torch.Generator().manual_seed(137);child=torch.randn((17,8),generator=generator,dtype=torch.float64)
    parent=torch.randn((17,3),generator=generator,dtype=torch.float64);groups=torch.tensor([0,0,1,1,1,2,2,2])
    actual=env['conf_pred'](child,parent,dict(enumerate(groups.tolist())))
    exact=torch.stack([actual[:,groups==i].max(1).values for i in range(3)],1);exact=exact/exact.sum(1,keepdim=True)
    error=float((exact-aggregate(child,groups,parent,'chils')).abs().max());assert error<1e-12
    return dict(author_function_executed=True,normalized_max_identity_error=error)