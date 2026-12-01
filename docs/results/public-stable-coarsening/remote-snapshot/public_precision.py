"""Threshold-grouped average precision for public gallery assignments."""
import torch

@torch.inference_mode()
def grouped_average_precision(values,positive):
    assert values.ndim==2 and positive.shape==(len(values),)
    ordered,indices=values.T.sort(dim=1,descending=True,stable=True)
    hits=positive[indices].double()
    cumulative=hits.cumsum(1)
    end=torch.ones_like(ordered,dtype=torch.bool)
    end[:,:-1]=ordered[:,:-1]!=ordered[:,1:]
    completed=torch.where(end,cumulative,torch.zeros_like(cumulative)).cummax(1).values
    previous=torch.cat([torch.zeros_like(completed[:,:1]),completed[:,:-1]],dim=1)
    increments=torch.where(end,cumulative-previous,torch.zeros_like(cumulative))
    ranks=torch.arange(1,len(values)+1,device=values.device,dtype=torch.float64)
    return ((cumulative/ranks)*increments).sum(1)/positive.sum().clamp_min(1)
