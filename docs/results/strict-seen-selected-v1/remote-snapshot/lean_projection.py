"""Deterministic projection for an exported public text index."""
import torch

@torch.inference_mode()
def project(query,bank,bias=None):
    if not len(query):return torch.empty((0,len(bank)),device=query.device,dtype=torch.float32)
    result=[]
    for part in query.split(128):
        block=torch.zeros((128,part.shape[1]),device=part.device,dtype=torch.float64)
        block[:len(part)]=part.double()
        scores=(block@bank.T)[:len(part)].float()
        result.append(scores if bias is None else scores+bias)
    return torch.cat(result)

@torch.inference_mode()
def project_tree(query,native,tree):
    logits=torch.zeros((len(query),tree['node_count']),device=query.device)
    logits[:,tree['leaf_nodes']]=100*native[:,tree['leaf_ids']]
    if len(tree['internal']):
        logits[:,tree['internal']]=100*project(query,tree['source'],tree['bias'])
    conditional=torch.zeros_like(logits)
    for group in tree['groups']:conditional[:,group]=logits[:,group].log_softmax(-1)
    result=torch.zeros_like(native)
    for ids,paths in tree['paths']:result[:,ids]=conditional[:,paths].sum(-1)
    return result/100
