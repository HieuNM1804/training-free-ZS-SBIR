"""Rebuild the fixed historical B1 geometry for an explicit pair of prompt banks."""

import copy
from types import SimpleNamespace

import torch
from torch.nn import functional as F




@torch.inference_mode()
def rebuild(sketch,photo,device="cuda"):
    # Match baseline/clip-text601-k8-sum, baselines/text601_k8_sum/geometry.py.
    # The beta-30 query consumes the text geometry only. Transport is never used.
    x,y = sketch.double().cpu(),photo.double().cpu()
    assert x.shape==y.shape==(601,512)
    def top(a,n):
        return torch.linalg.svd(a,full_matrices=False).Vh[:n].T.contiguous()
    def exclude(a,q):
        return F.normalize(a-(a@q)@q.T,dim=1)
    def geometry(a,power):
        _,s,v = torch.linalg.svd(a,full_matrices=False)
        spec = s.square()/len(a)
        return v.T.contiguous(),(spec+.1*spec.max()).pow(power)
    domain = top(x-y,4)
    x = exclude(x,domain)
    common = top(x,1)
    x = exclude(x,common)
    inp,alpha = geometry(x,-.125)
    atoms = F.normalize((x@inp)*alpha,dim=1)
    target = exclude(y,top(y,2))
    out,beta = geometry(target,-.5)
    fields = dict(domain=domain,common=common,input_basis=inp,input_scale=alpha,
                  atoms=atoms,target=target,output_basis=out,output_scale=beta)
    b = SimpleNamespace(**{k:v.to(device) for k,v in fields.items()})
    b.output_atoms = ((b.target@b.output_basis)*b.output_scale)@b.output_basis.T
    return b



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

