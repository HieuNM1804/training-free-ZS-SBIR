"""Rank-one score intervention; downstream text construction is unchanged."""
import torch
from torch.nn.functional import normalize
from vector_query import vector_query


def erase(x,direction):
    d=normalize(direction.double(),dim=-1)
    projected=x-(x@d)[:,None]*d
    assert float((projected@d).abs().max())<1e-12
    opposite=x-(x@(-d))[:,None]*(-d)
    assert torch.equal(projected,opposite)
    return normalize(projected,dim=-1)


def score(q,source,direction=None):
    q=normalize(q.double(),dim=-1)
    return q@source.T if direction is None else erase(q,direction)@erase(source,direction).T


def construct(model,q,scores):
    values,ids=scores.topk(8,dim=-1)
    weights=(100*values).softmax(-1)
    posterior=torch.zeros_like(scores).scatter_(1,ids,weights)
    return vector_query(model,q,posterior),ids.cpu(),weights.cpu()
