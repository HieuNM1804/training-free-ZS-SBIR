import torch
from torch.nn.functional import normalize
@torch.inference_mode()
def query(model,sketches,k,beta):
    result=[]
    for batch in sketches.split(128):
        q=normalize(batch.double(),dim=-1)
        q=normalize(q-(q@model.domain)@model.domain.T,dim=-1)
        semantic=normalize(q-(q@model.common)@model.common.T,dim=-1)
        q=normalize((semantic@model.input_basis)*model.input_scale,dim=-1)
        values,ids=(q@model.atoms.T).topk(k,dim=-1)
        weights=(beta*values).softmax(dim=-1)
        text=(model.target[ids]*weights[:,:,None]).sum(1)
        text=normalize(((text@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1)
        result.append(normalize(text,dim=-1).float())
    return torch.cat(result)

