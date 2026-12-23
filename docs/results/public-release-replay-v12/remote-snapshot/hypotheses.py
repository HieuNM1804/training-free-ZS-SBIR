"""Query-independent maximum evidence over alternative public text queries."""
import torch
@torch.inference_mode()
def maximum_text_evidence(query_scores,gallery_log_probability,k=2,prior_strength=1.):
    values,indices=query_scores.topk(k,dim=1)
    prior=100*prior_strength*(values-values[:,:1])
    rows=[]
    for lo in range(0,len(query_scores),16):
        evidence=gallery_log_probability[:,indices[lo:lo+16]].permute(1,0,2)
        rows.append((evidence+prior[lo:lo+16,None,:]).amax(-1))
    return torch.cat(rows)
