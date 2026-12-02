"""Pair-local QuickGELU routing with unchanged sketch amplitudes."""
import torch
from torch.nn.functional import cosine_similarity


def pair_features(reader,q,photo_gate):
    n,m=len(q['y']),len(photo_gate)
    y=q['y'][:,None].expand(n,m,-1).reshape(n*m,-1)
    z=q['z'][:,None].expand(n,m,-1).reshape(n*m,-1)
    gate=photo_gate[None].expand(n,m,-1).reshape(n*m,-1)
    return reader.project(y,z,gate).reshape(n,m,-1)


def pair_scores(reader,bridge,q,photo_gate,gallery):
    f=pair_features(reader,q,photo_gate)
    t=bridge(f.reshape(-1,512)).reshape(f.shape)
    return cosine_similarity(t,gallery[None],dim=-1)


def take(q,index):
    return {k:v[index] for k,v in q.items() if isinstance(v,torch.Tensor)}
