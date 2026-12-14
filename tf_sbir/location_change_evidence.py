"""Bound the extra evidence for a photo by its change in the sketch's spatial support."""

import torch
from torch.nn import functional as F


def assignment(u,delta,raw,words):
    length=delta.norm(dim=2)
    total=length.sum(1,keepdim=True).clamp_min(1e-20)
    a=(length/total)[:,:,None]
    values=F.normalize(raw,dim=2)
    local=u[:,None]+total[:,:,None]*(values-(a*values).sum(1,keepdim=True))
    logits=100*(local@words.T)
    # A(i|w) is the original share of location i in the square-root
    # agreement for word w. Factors constant across positions cancel.
    channel=(a.clamp_min(1e-30).log()+.5*logits.log_softmax(2)).softmax(1)
    return channel,logits.softmax(2),a


def penalty(p,g,channel):
    # Multiplying the joint law p(w) A(i|w) by g(w) and marginalizing w
    # gives evidence for each patch. Its normalization is the word overlap.
    joint=channel*p[:,None,:]
    mass=joint.sum(2)
    total=p@g.T
    support=joint.flatten(0,1)@g.T
    log=lambda x:x.clamp_min(1e-30).log()
    evidence=log(support.view(len(p),channel.size(1),len(g)))-log(mass)[:,:,None]
    lower=(mass[:,:,None]*evidence).sum(1)
    return log(total)-lower


def controls(channel):
    k=channel.shape[1]
    shift=torch.arange(channel.shape[2],device=channel.device)
    loc=torch.arange(k,device=channel.device)[:,None]
    # Reassign the per-word conditional law without changing p(w).
    yield "spatial",channel
    yield "wrong_word",channel.roll(channel.shape[2]//2,2)
    # Preserve each word's probability multiset while breaking shared positions.
    yield "scramble",channel.gather(1,((loc+shift[None])%k)[None].expand_as(channel))
