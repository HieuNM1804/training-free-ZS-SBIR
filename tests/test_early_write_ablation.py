import torch
from types import SimpleNamespace
from torch import nn
from torch.nn import functional as F

from tf_sbir.early_write_ablation import components
from tf_sbir.conditional_patch_response import read
from tf_sbir.withheld_visual_retrieval import direction
from tf_sbir.successive_patch_writes import finish, messages


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1 = nn.LayerNorm(12)
        self.attn = nn.MultiheadAttention(12,3)
        nn.init.normal_(self.attn.in_proj_bias)
        nn.init.normal_(self.attn.out_proj.bias)


@torch.no_grad()
def test_mass_positions_and_cls_key_query_paths():
    torch.manual_seed(43)
    layer = Block().double()
    cls = torch.randn(2,4,12,dtype=torch.double)
    p = torch.randn(7,4,12,dtype=torch.double)
    z, err = components(layer,cls,p)
    assert err.max() < 1e-12
    base = read(layer,cls,p)[0]
    torch.testing.assert_close(z[:2],base[3:5])
    # Get the four Q/K combinations through nn.MultiheadAttention itself.
    patch = layer.ln_1(p)
    q = layer.ln_1(cls)
    combinations = {}
    for i in (0,1):
        for j in (0,1):
            keys = torch.cat((q[j:j+1],patch))
            _, weights = layer.attn(q[i:i+1],keys,keys,average_attn_weights=False)
            combinations[i,j] = weights[:,:,0,1:]
    a, b = combinations[1,1], combinations[0,0]
    dist = [a,b,b.sum(2,keepdim=True)*F.normalize(a,p=1,dim=2),
           a.sum(2,keepdim=True)*F.normalize(b,p=1,dim=2),combinations[1,0],combinations[0,1]]
    values = F.linear(patch,layer.attn.in_proj_weight.chunk(3)[-1]).reshape(len(p),4,3,4)
    for j, w in enumerate(dist):
        m = torch.einsum("bhs,sbhd->bhd",w,values).flatten(1)
        torch.testing.assert_close(z[j], m @ layer.attn.out_proj.weight.T)


@torch.no_grad()
def test_identical_cls_inputs_remove_all_intervention_effects():
    torch.manual_seed(42)
    cls = torch.randn(1,3,12).expand(2,-1,-1)
    y, _ = components(Block(),cls,torch.randn(49,3,12))
    torch.testing.assert_close(y,y[:1].expand_as(y))


@torch.no_grad()
def test_one_pass_message_reuses_patches_and_matches_withheld_branch():
    torch.manual_seed(42)
    first,last = Block().double(),Block().double()
    first.ln_2 = nn.LayerNorm(12).double()
    first.mlp = nn.Sequential(nn.Linear(12,24),nn.GELU(),nn.Linear(24,12)).double()
    projection = torch.randn(12,8,dtype=torch.double)
    visual = SimpleNamespace(ln_post=nn.LayerNorm(12).double(),proj=projection)
    visual.ln_post.weight.normal_()
    reader = SimpleNamespace(blocks=[first,last],visual=visual)
    before = torch.randn(8,4,12,dtype=torch.double)
    after = torch.randn_like(before)
    original = after.clone()
    actual = direction(reader,before,after)
    cls = finish(first,messages(first,before[0],before[1:])[[0,2]])
    z = components(last,cls,after[1:])[0][1]
    ref = F.normalize(((z-z.mean(1,keepdim=True))*visual.ln_post.weight)@projection)
    torch.testing.assert_close(actual,ref)
    torch.testing.assert_close(original,after)
    alone = direction(reader,before[:,1:2],after[:,1:2])
    torch.testing.assert_close(actual[1],alone[0])
