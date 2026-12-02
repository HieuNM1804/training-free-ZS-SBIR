import torch
from torch.nn.functional import normalize

@torch.inference_mode()
def vector_query(model, q, probabilities):
    rows=[]
    for raw,p in zip(q.double().split(128),probabilities.double().split(128)):
        raw=normalize(raw,dim=-1)
        x=normalize(raw-(raw@model.domain)@model.domain.T,dim=-1)
        x=normalize(x-(x@model.common)@model.common.T,dim=-1)
        x=normalize((x@model.input_basis)*model.input_scale,dim=-1)
        text=8*p@model.target
        transport=(x@model.rotation_left)@model.rotation_right
        text=.9*text+.1*transport
        text=normalize(((text@model.output_basis)*model.output_scale)@model.output_basis.T,dim=-1)
        rows.append(normalize(text,dim=-1).float())
    return torch.cat(rows)
