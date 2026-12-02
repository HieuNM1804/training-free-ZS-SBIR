"""Use sketch gates to read candidate amplitudes; query text remains fixed."""
import torch
from torch.nn.functional import cosine_similarity


def features(reader,query_gate,photo):
    n,m=len(query_gate),len(photo['y'])
    y=photo['y'][None].expand(n,m,-1).reshape(n*m,-1)
    z=photo['z'][None].expand(n,m,-1).reshape(n*m,-1)
    gate=query_gate[:,None].expand(n,m,-1).reshape(n*m,-1)
    return reader.project(y,z,gate).reshape(n,m,-1)


def scores(reader,text,gate,photo):
    return cosine_similarity(text[:,None],features(reader,gate,photo),dim=-1)
