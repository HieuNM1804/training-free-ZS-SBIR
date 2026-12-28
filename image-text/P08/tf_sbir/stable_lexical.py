"""Evaluate the local word distribution in log space with no lower bound on positive total mass."""

import torch
from torch.nn import functional as F


def log_agreement(u,reflected,prior,mass,total,values,words):
    direction = F.normalize(values,dim=2)
    offset = direction-(mass[:,:,None]*direction).sum(1,keepdim=True)
    x = u[:,None,:]+total[:,:,None]*offset
    logprob = F.log_softmax(100*(x @ words.T),dim=-1)
    shift = 100*((reflected-u) @ words.T)
    logpool = torch.logsumexp(mass.log()[:,:,None]+.5*logprob,dim=1)
    return F.softmax(logpool+.5*(shift+prior.log()),dim=1)
