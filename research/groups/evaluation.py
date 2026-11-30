"""Canonical evaluator and independent rank formula for oracle-priority lists."""
import torch
from data import _retrieval_metrics

def evaluate(q,g,ql,gl,predicted,split):
    cutoff=200 if split=='sketchy_2' else len(g);pk=200 if split=='sketchy_2' else 100
    levels=torch.linspace(.75,-.75,cutoff)
    ordered=torch.stack((levels,(1-levels.square()).sqrt()),dim=1);unit=torch.tensor([[1.,0.]])
    aps=[];precisions=[];max_error=0.;max_precision_error=0.
    gallery_labels=gl.to(g.device)
    for lo in range(0,len(q),128):
        scores=q[lo:lo+128]@g.T
        if predicted is not None:
            scores=scores+2*(gallery_labels[None,:]==predicted[lo:lo+128,None].to(g.device))
        assert torch.isfinite(scores).all()
        ranks=scores.argsort(1,descending=True)[:,:cutoff].cpu()
        hits=(gl[ranks]==ql[lo:lo+len(ranks),None]).float()
        ap=((hits.cumsum(1)/torch.arange(1,cutoff+1)*hits).sum(1)/hits.sum(1).clamp_min(1))
        precision=hits[:,:pk].mean(1)
        for i,rank in enumerate(ranks):
            ca,cp,_,_=_retrieval_metrics(unit,ordered,ql[lo+i:lo+i+1],gl[rank],split)
            max_error=max(max_error,abs(float(ca)-float(ap[i])))
            max_precision_error=max(max_precision_error,abs(float(cp)-float(precision[i])))
        aps.append(ap);precisions.append(precision)
    assert max_error<2e-6 and max_precision_error<2e-6
    return torch.cat(aps),torch.cat(precisions),dict(ap_max_error=max_error,precision_max_error=max_precision_error)
