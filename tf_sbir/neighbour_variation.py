"""Covariance of patch differences between visually similar fixed reference photos."""

import torch
from torch.nn import functional as F


def positive_root(a):
    vals,basis=torch.linalg.eigh((a+a.T)/2)
    return (basis*vals.clamp_min(0).sqrt())@basis.T


@torch.inference_mode()
def estimate(native, patch):
    n,d=patch.shape
    mu=patch.double().mean(0)
    centered=(patch.double()-mu).float()
    # All rows occur exactly once as a source. The sole excluded edge is the
    # self-loop on the same index. Separate rows with the same pixels remain neighbors.
    perm=torch.randperm(n,generator=torch.Generator().manual_seed(42)).to(patch.device)
    controls=centered[perm]
    avg=torch.empty_like(centered)
    permuted_avg=torch.empty_like(centered)
    incoming=torch.zeros(n,device=patch.device,dtype=torch.float64)
    for i in range(0,n,192):
        j=slice(i,i+192)
        logits=30*(native[j]@native.T)
        local=torch.arange(len(logits),device=patch.device)
        logits[local,local+i]=-torch.inf
        w=logits.softmax(1)
        avg[j]=w@centered
        permuted_avg[j]=w@controls
        incoming+=w.double().sum(0)
    assert abs(incoming.sum().item()/n-1)<1e-6
    # Use float64 CPU LAPACK for the compact covariance matrices.
    raw=centered.double()
    all_pairs=(2/n)*(raw.T@raw)
    def difference_covariance(x,mean_neighbor):
        x=x.double()
        cross=x.T@mean_neighbor.double()
        return ((x.T@(x*(1+incoming[:,None]))-cross-cross.T)/n).cpu()
    total=all_pairs.cpu()
    within=difference_covariance(centered,avg)
    wrong=difference_covariance(controls,permuted_avg)
    eye=torch.eye(d,dtype=torch.float64)
    ridge=total.trace()/d
    total_inv=torch.linalg.inv(total+ridge*eye)
    within_inv=torch.linalg.inv(within+ridge*eye)
    wrong_inv=torch.linalg.inv(wrong+ridge*eye)
    # KISSME uses the positive part of the difference in inverse covariances.
    return {"mean":mu.float().cpu(),"white":positive_root(total_inv).float(),
            "within":positive_root(within_inv).float(),"odds":positive_root(within_inv-total_inv).float(),
            "wrong":positive_root(wrong_inv-total_inv).float(),
            "neighbor_trace":float(within.trace()),"null_trace":float(total.trace()),
            "wrong_trace":float(wrong.trace()),"ridge":float(ridge)}


class Geometry:
    def __init__(self, ref, statistics):
        self.ref=ref
        self.stats={k:v.cuda() for k,v in statistics.items() if isinstance(v,torch.Tensor)}

    def read(self, data, role):
        u,v=data["native"],data["patch"]
        sk=role=="sketch"
        ref=self.ref
        t=torch.cat([ref.model.describe(z)[0] for z in u.split(128)]) if sk else u
        word=(100*(u@(ref.source if sk else ref.target).T)).softmax(1)
        out={"t":t,"v":v,"word":word}
        for name in ("white","within","odds","wrong"):
            out[name]=F.normalize((v-self.stats["mean"])@self.stats[name],dim=1)
        return out


def scores(q,g,sl):
    dot=lambda k:q[k][sl]@g[k].T
    b,v,w=dot("t"),dot("v"),dot("word")
    base=.75*b+.25*v
    out={"baseline1":b,"patch_only":v,"previous":base,"public_word_factor":w*base,"words_only":w}
    for name in ("white","within","odds","wrong"):
        pure=dot(name)
        out[name+"/image"]=pure
        out[name+"/b1"]=.75*b+.25*pure
        out[name+"/words"]=w*out[name+"/b1"]
    return out
