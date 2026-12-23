"""Batch the KD-SBIR computation, retaining CPU topk and its tie ordering."""
import torch
from torch.nn import functional as F

@torch.inference_mode()
def evaluate(query,gallery,query_labels,gallery_labels,split,verify=False,block=8):
    ql=query_labels.cpu();gl=gallery_labels.cpu();n=len(query)
    map_k=200 if split=='sketchy_2' else 0;p_k=200 if split=='sketchy_2' else 100
    limit=min(map_k or len(gallery),len(gallery))
    ranks=torch.arange(1,limit+1,dtype=torch.float32)
    ap=torch.zeros(n);precision=torch.zeros(n)
    for start in range(0,n,block):
        raw=query[start:start+block]
        cosine=F.cosine_similarity(raw[:,None,:],gallery[None,:,:],dim=-1).cpu()
        score=((cosine+1.0)*0.5).clamp(min=torch.finfo(cosine.dtype).eps,max=1.0)
        order=score.topk(limit,sorted=True,dim=-1).indices
        relevant=gl[order].eq(ql[start:start+len(raw),None])
        porder=score.topk(min(p_k,len(gallery)),dim=-1).indices
        precision[start:start+len(raw)]=gl[porder].eq(ql[start:start+len(raw),None]).sum(-1).float()/p_k
        for row in range(len(raw)):
            positions=ranks[relevant[row]]
            if len(positions):ap[start+row]=((torch.arange(len(positions),dtype=torch.float32)+1)/positions).mean()
        if verify and (start==0 or start+block>=n or start//block==n//(2*block)):
            for row in [0,len(raw)-1]:
                official=F.cosine_similarity(raw[row].unsqueeze(0),gallery).cpu()
                assert torch.equal(official,cosine[row]),float((official-cosine[row]).abs().max())
                assert torch.equal(order[row],score[row].topk(limit,sorted=True).indices)
    return ap.mean(),precision.mean(),map_k,p_k
