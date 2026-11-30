import numpy as np
import torch
from scipy.special import logsumexp

def build(levels,logits,budget=128):
    start=next(i for i,y in enumerate(levels) if int(y.max())+1<=budget)
    atoms=levels[start];count=int(atoms.max())+1
    x=logits.cpu().double();x=x-x.logsumexp(1,keepdim=True)
    sums=torch.zeros(count,x.shape[1],dtype=torch.float64).index_add_(0,atoms,x).numpy()
    sizes=torch.bincount(atoms).numpy();representative=[int(torch.where(atoms==i)[0][0]) for i in range(count)]
    nodes=[dict(atoms=np.array([i]),vector=sums[i],size=int(sizes[i]),children=[]) for i in range(count)]
    previous=list(range(count))
    for partition in levels[start+1:]+[torch.zeros(len(atoms),dtype=torch.long)]:
        groups={}
        for i in previous:
            p=int(partition[representative[int(nodes[i]['atoms'][0])]])
            groups.setdefault(p,[]).append(i)
        current=[]
        for children in groups.values():
            if len(children)==1:current.append(children[0]);continue
            nodes.append(dict(atoms=np.concatenate([nodes[i]['atoms'] for i in children]),
                vector=sum(nodes[i]['vector'] for i in children),size=sum(nodes[i]['size'] for i in children),children=children))
            current.append(len(nodes)-1)
        previous=current
    assert len(previous)==1
    return dict(nodes=nodes,atoms=atoms,count=count,start_level=start,root=previous[0])

def independent(tree):
    scores=[];stop=[];nodes=tree['nodes']
    for n in nodes:
        single=float(logsumexp(n['vector'])-np.log(len(n['vector'])))
        split=sum(scores[i] for i in n['children']) if n['children'] else -np.inf
        stop.append(single>=split);scores.append(max(single,split))
    selected=[]
    def visit(i):
        if stop[i]:selected.append(i)
        else:
            for j in nodes[i]['children']:visit(j)
    visit(tree['root'])
    return labels(tree,selected),selected

def labels(tree,selected):
    assigned=torch.full((tree['count'],),-1,dtype=torch.long)
    for group,i in enumerate(selected):
        ids=torch.from_numpy(tree['nodes'][i]['atoms'])
        assert (assigned[ids]<0).all();assigned[ids]=group
    assert (assigned>=0).all()
    return assigned[tree['atoms']]
