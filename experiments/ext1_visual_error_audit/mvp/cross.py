"""Positive spectral projection of the frozen cross-head bilinear form, no data fit."""
import sys
import torch
from torch.nn import functional as F

from experiments.ext1_visual_error_audit import capture as io
from experiments.ext1_visual_error_audit.mvp import freeze, score


def projection(op):
    B = freeze.linear(torch.eye(768,dtype=torch.float64),
                      {k:v.cpu().double() for k,v in op.items()})
    G = B @ B.T
    head = torch.arange(768)//64
    cross = G * (head[:,None]!=head[None,:])
    assert cross.diagonal().abs().max()==0
    eig, axes = torch.linalg.eigh(cross)
    pos = eig>0
    P = axes[:,pos] * eig[pos].sqrt()
    N = axes[:,~pos] * (-eig[~pos]).sqrt()
    torch.testing.assert_close(P @ P.T - N @ N.T,cross,rtol=0,atol=1e-10)
    assert 0<int(pos.sum())<768 and torch.isfinite(P).all()
    return P.float().cuda(),eig


def encode(role,P=None):
    values, old, op, log = freeze.cached(role)
    if P is None:
        P, eig = projection(op)
    else:
        r, eig = projection(op)
        # The identical basis is used on both modalities even for repeated eigenvalues.
        torch.testing.assert_close(P @ P.T,r @ r.T,rtol=1e-5,atol=1e-6)
    encoded = []
    err = 0.
    for lo in range(0,len(values),256):
        sl = slice(lo,lo+256)
        a = old["attention"][sl].cuda()
        y = (a.unsqueeze(-2) @ values[sl].cuda()).squeeze(-2).flatten(1)
        orig = F.normalize(freeze.linear(y,op),dim=1)
        err = max(err,float((orig-old["visual"][sl].cuda()).abs().max()))
        encoded.append(F.normalize(y @ P,dim=1))
    assert err<1e-5
    out = torch.cat(encoded)
    torch.testing.assert_close(out.norm(dim=1),torch.ones(len(out),device=out.device),atol=1e-5,rtol=0)
    log["max_replay_error"] = err
    print("mapped",role,tuple(out.shape),"error",err,flush=True)
    return out,log,P,eig


@torch.inference_mode()
def main(commit):
    io.setup()
    q,qlog,P,eig = encode("sketch")
    g,glog,_,_ = encode("photo",P)
    score.run("cross",commit,[__file__],lambda sl:q[sl] @ g.T,
              {"eigenvalues":eig.numpy(),"output_width":P.shape[1]},[qlog,glog])


if __name__=="__main__":
    main(sys.argv[1])
