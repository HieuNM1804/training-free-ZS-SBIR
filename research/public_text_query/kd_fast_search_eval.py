"""Full-data search metric; matrix cosine can differ by floating-point rounding."""
import torch
from torch.nn import functional as F

@torch.inference_mode()
def evaluate(query,gallery,query_labels,gallery_labels,split,block=128):
    ql=query_labels.to(query.device);gl=gallery_labels.to(query.device);n=len(query)
    mk=200 if split=='sketchy_2' else 0;pk=200 if split=='sketchy_2' else 100
    limit=min(mk or len(gallery),len(gallery))
    ranks=torch.arange(1,limit+1,dtype=torch.float32,device=query.device)
    ap=torch.zeros(n,device=query.device);precision=torch.zeros(n,device=query.device)
    gn=F.normalize(gallery,dim=-1,eps=1e-8)
    for start in range(0,n,block):
        qn=F.normalize(query[start:start+block],dim=-1,eps=1e-8)
        cosine=qn@gn.T
        score=((cosine+1.0)*0.5).clamp(min=torch.finfo(cosine.dtype).eps,max=1.0)
        order=score.topk(limit,sorted=True,dim=-1).indices
        relevant=gl[order].eq(ql[start:start+len(qn),None])
        porder=score.topk(min(pk,len(gallery)),dim=-1).indices
        precision[start:start+len(qn)]=gl[porder].eq(ql[start:start+len(qn),None]).sum(-1).float()/pk
        hits=relevant.float();count=hits.sum(-1)
        ap[start:start+len(qn)]=((hits.cumsum(-1)/ranks)*hits).sum(-1)/count.clamp_min(1)
    return ap.cpu().mean(),precision.cpu().mean(),mk,pk
