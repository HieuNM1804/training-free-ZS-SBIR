"""Label-dependent disjoint-class diagnostic; never an inference component."""
import torch
from selector import score


def diagnostic_scores(q,source,paths,sketch,photo):
    classes=sketch['classes'];assert classes==photo['classes']
    from pathlib import Path
    labels=torch.tensor([classes.index(Path(p).parent.name) for p in paths])
    delta=sketch['means']['native']-photo['means']['native']
    result=torch.empty(len(q),601,device=q.device,dtype=torch.float64);folds=[]
    for fold in range(2):
        held=torch.arange(fold,len(classes),2);train=torch.arange(1-fold,len(classes),2)
        ix=torch.where(torch.isin(labels,held))[0]
        direction=delta[train].mean(0).cuda()
        result[ix.cuda()]=score(q[ix.cuda()],source,direction)
        folds.append(dict(query_classes=[classes[i] for i in held],anchor_classes=[classes[i] for i in train],queries=len(ix)))
    assert sum(x['queries'] for x in folds)==len(q)
    return result,folds
