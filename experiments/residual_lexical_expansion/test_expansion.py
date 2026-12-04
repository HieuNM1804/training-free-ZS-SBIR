"""Algebraic and admission checks with synthetic, unrelated vectors."""
from types import SimpleNamespace
import torch
from torch.nn.functional import normalize

from expansion import exchange, frame, methods, readout


def test_necessary_crossing():
    coarse_ids=torch.arange(8)[None]
    scores=torch.tensor([[.8,.7,.6,.5,.45,.4,.35,.3]],dtype=torch.float64)
    u=torch.tensor([[1.,1.]],dtype=torch.float64)
    context=torch.tensor([[1.,0.]],dtype=torch.float64)
    fine=torch.tensor([[.6,.4],[.21,.5],[.1,-.25],[.8,-.3],[.1,-.1],[.14,.02],[.1,.03],[.15,.02]],dtype=torch.float64)
    ids,_=readout(u,context,coarse_ids,scores,fine,'residual')
    flat,_=readout(u,context,coarse_ids,scores,fine,'flat')
    assert set(ids[0][ids[0]>=601].tolist())=={602}
    assert {601,602}.issubset(set(flat[0].tolist()))


def test_preserve_scores_and_mass():
    g=torch.Generator().manual_seed(47)
    def rows(n):
        return normalize(torch.randn(n,33,generator=g,dtype=torch.float64),dim=-1)
    a=rows(601)
    base=SimpleNamespace(atoms=a,output_basis=torch.eye(33,dtype=torch.float64),output_scale=torch.ones(33,dtype=torch.float64))
    bank={'fine':rows(45),'target':rows(646)}
    u=rows(5)
    outputs,ids,_,checks=methods(base,bank,u)
    assert all(v.isfinite().all() for v in outputs.values()) and max(checks.values())<1e-12
    assert (ids['matched_flat']>=601).equal(ids['residual']>=601)
    coarse,score,basis,ctx,res=frame(u,a)
    for name,(altered,_) in exchange(u,rows(5),basis,ctx,res).items():
        torch.testing.assert_close(altered.norm(dim=1),u.norm(dim=1))
        if name=='residual':
            torch.testing.assert_close((a[coarse]*altered[:,None]).sum(2),score)
