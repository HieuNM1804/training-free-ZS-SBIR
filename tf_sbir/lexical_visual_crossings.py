"""Post-scoring attribution of all changed positive-negative orders under a lexical multiplier."""

import torch


def relation(x,y):
    # 0,1,2 mean that the first photo loses, ties or wins.
    return (x>y).to(torch.int16)*2 + (x==y).to(torch.int16)


def histogram(channels):
    """Joint trits in order before, after, before*W, after*W, W alone."""
    code = None
    for x,y in channels:
        step = relation(x.unsqueeze(-1),y.unsqueeze(-2))
        code = step if code is None else code*3+step
    n = len(code)
    assert code.size(1)*code.size(2) < 2**24
    # A single row has fewer than 2**24 comparisons. Exact integer bins in FP32.
    return torch.stack([torch.histc(row.float(),bins=243,min=-.5,max=242.5) for row in code]).long()


def pairs(before,after,word,positive,k,tile=512):
    # Caller supplies queries from the same class with the same original gallery.
    x = torch.stack([before,after,before*word,after*word,word],2)
    good, bad = x[:,positive], x[:,~positive]
    ids = bad[:,:,2].topk(k,dim=1).indices
    top = bad.gather(1, ids[:,:,None].expand(-1,-1,5))
    def tally(wrong):
        out = torch.zeros((len(x),243),device=x.device,dtype=torch.long)
        for start in range(0,good.size(1),tile):
            a = good[:,start:start+tile]
            out += histogram([(a[:,:,j],wrong[:,:,j]) for j in range(5)])
        assert (out.sum(1)==good.size(1)*wrong.size(1)).all()
        return out
    return tally(bad),tally(top)


def direct(before,after,word,positive):
    # Independent exact same query-level counts using binary search in sorted wrong scores.
    x = torch.stack([before,after,before*word,after*word,word],1)
    good = x[:,:,positive].contiguous()
    bad = x[:,:,~positive].sort(2).values
    strict = torch.searchsorted(bad,good.contiguous(),right=False).sum(2)
    weak = torch.searchsorted(bad,good.contiguous(),right=True).sum(2)
    return torch.stack([strict,weak-strict],2)
