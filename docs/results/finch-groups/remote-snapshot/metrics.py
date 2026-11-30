import torch
from data import _retrieval_metrics

def quality(partition,truth):
    k=int(partition.max())+1;c=int(truth.max())+1
    counts=torch.bincount(partition*c+truth,minlength=k*c).reshape(k,c).double()
    size=counts.sum(1);class_size=counts.sum(0);n=float(size.sum())
    return dict(groups=k,purity=float(counts.max(1).values.sum()/n),
        bcubed_precision=float((counts.square()/size[:,None]).sum()/n),
        bcubed_recall=float((counts.square()/class_size[None,:]).sum()/n),
        largest=int(size.max()),singletons=int((size==1).sum()))

def evaluate(q,g,ql,gl,split,primary=None):
    cutoff=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    levels=torch.linspace(.75,-.75,cutoff);ordered=torch.stack((levels,(1-levels.square()).sqrt()),1)
    unit=torch.tensor([[1.,0.]]);aps=[];ps=[];maxap=0.;maxp=0.
    for lo in range(0,len(q),128):
        rank=(q[lo:lo+128]@g.T).argsort(1,descending=True)
        if primary is not None:
            score=primary[lo:lo+128].gather(1,rank)
            rank=rank.gather(1,score.argsort(dim=1,descending=True,stable=True))
        rank=rank[:,:cutoff].cpu();hit=(gl[rank]==ql[lo:lo+len(rank),None]).float()
        ap=(hit.cumsum(1)/torch.arange(1,cutoff+1)*hit).sum(1)/hit.sum(1).clamp_min(1)
        precision=hit[:,:pk].mean(1)
        for i,r in enumerate(rank):
            ca,cp,_,_=_retrieval_metrics(unit,ordered,ql[lo+i:lo+i+1],gl[r],split)
            maxap=max(maxap,abs(float(ca)-float(ap[i])));maxp=max(maxp,abs(float(cp)-float(precision[i])))
        aps.append(ap);ps.append(precision)
    assert maxap<2e-6 and maxp<2e-6
    return torch.cat(aps),torch.cat(ps),dict(ap_max_error=maxap,precision_max_error=maxp)
