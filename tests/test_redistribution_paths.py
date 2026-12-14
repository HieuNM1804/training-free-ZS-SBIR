from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.redistribution_paths import decompose,KEYS
from tf_sbir.cls_redistribution_control import outputs
from tf_sbir.successive_patch_writes import finish
from experiments.redistribution_paths.study import geometry


@torch.no_grad()
def test_preserving_bias_and_expanding_patch_mass_are_independent_interventions():
    torch.manual_seed(42)
    b = SimpleNamespace(ln_1=nn.LayerNorm(12).double(),ln_2=nn.LayerNorm(12).double(),
        attn=nn.MultiheadAttention(12,3).double(),mlp=nn.Linear(12,12).double())
    b.attn.out_proj.bias.normal_()
    b.attn.in_proj_bias.normal_()
    v = SimpleNamespace(class_embedding=torch.randn(12,dtype=torch.double),
        positional_embedding=torch.randn(8,12,dtype=torch.double),ln_pre=nn.LayerNorm(12).double(),
        ln_post=nn.LayerNorm(12).double(),proj=torch.randn(12,9,dtype=torch.double))
    x = torch.randn(8,5,12,dtype=torch.double)
    reader = SimpleNamespace(visual=v,blocks=[b])
    values,stats = decompose(reader,x)
    ref,_ = outputs(reader,x)
    torch.testing.assert_close(values[[0,6,8,14]],ref[:4])
    z = b.ln_1(x)
    empty = z.clone()
    empty[0] = 0
    def projected(h):
        return F.normalize(v.ln_post(h) @ v.proj,dim=-1)
    # Zeroing only the value input at the self position leaves the projection bias intact.
    reduced,_ = b.attn(z[:1],z,empty,need_weights=False)
    h = x[0]+reduced[0]
    torch.testing.assert_close(projected(h),values[KEYS.index("path_0101")])
    torch.testing.assert_close(projected(finish(b,h)),values[KEYS.index("path_0100")])
    assert torch.isfinite(stats).all()


def test_shared_score_preference_matches_full_score_matrix():
    torch.manual_seed(42)
    q,g = torch.randn(17,12,dtype=torch.double),torch.randn(24,12,dtype=torch.double)
    scores = q @ g.T
    share = scores.mean(0).var(correction=0)/scores.var(1,correction=0).mean()
    torch.testing.assert_close(geometry(q,g)[-1],share)
