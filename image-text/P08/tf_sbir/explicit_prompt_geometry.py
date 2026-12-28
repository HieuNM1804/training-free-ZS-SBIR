"""Rebuild the fixed historical B1 geometry for an explicit pair of prompt banks."""

import copy
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from tf_sbir import residual_word_exchange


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


def operators(b):
    # Basis signs are arbitrary. Compare the actual linear operators.
    return (b.domain@b.domain.T,b.common@b.common.T,b.atoms@b.atoms.T,
            (b.input_basis*b.input_scale)@b.input_basis.T,b.target,b.output_atoms,
            (b.output_basis*b.output_scale)@b.output_basis.T)


def check_legacy(previous,rebuilt):
    return [float((a-b).abs().max()) for a,b in zip(operators(previous),operators(rebuilt),strict=True)]


@torch.inference_mode()
def use(model,banks,b1):
    """Return a separate text reader with the same frozen image encoder and seen references."""
    clone = copy.copy(model)
    nouns = clone.nouns = copy.copy(model.nouns)
    nouns.draw,nouns.photo = [F.normalize(x.float(),dim=1) for x in banks]
    nouns.b1 = b1
    nouns.atoms = b1.output_atoms.float()
    nouns.dual_atoms = nouns.atoms@nouns.dual
    clone.axes_by_name = residual_word_exchange.planes(nouns.draw,nouns.photo)
    return clone
