import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.successive_patch_writes import grid


class SmallBlock(nn.Module):
    def __init__(self, d=12):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, 3)
        nn.init.normal_(self.attn.in_proj_bias)
        nn.init.normal_(self.attn.out_proj.bias)
        self.ln_1 = nn.LayerNorm(d)
        self.ln_2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 20), nn.GELU(), nn.Linear(20, d))

    def forward(self, x):
        h = self.ln_1(x)
        z = x + self.attn(h,h,h,need_weights=False)[0]
        return z + self.mlp(self.ln_2(z))


def direct(b, x, route):
    h = b.ln_1(x)
    _, weights = b.attn(h, h, h, average_attn_weights=False)
    p = weights[:,:,0,:].clone()
    if route == 1:
        p[:,:,1:] = p[:,:,1:].mean(2, keepdim=True)
    value = F.linear(h, b.attn.in_proj_weight.chunk(3)[2])
    if route == 0:
        value[1:] = 0.
    # The complete value bias has its own path and keeps unit total weight.
    value = value + b.attn.in_proj_bias.chunk(3)[2]
    out = torch.einsum("bhs,sbhd->bhd", p, value.reshape(len(x), x.size(1), 3, 4))
    z = x[0] + b.attn.out_proj(out.flatten(1))
    cls = z + b.mlp(b.ln_2(z))
    return torch.cat((cls[None], b(x)[1:]))


@torch.no_grad()
def test_every_intervention_matches_an_independent_full_forward():
    torch.manual_seed(42)
    first, last = SmallBlock().double(), SmallBlock().double()
    x = torch.randn(8, 4, 12, dtype=torch.float64)
    read = lambda h: F.normalize(h, dim=-1)
    y, error = grid(first, last, x, read)
    assert error < 1e-12
    for i in range(3):
        for j in range(3):
            ref = read(direct(last, direct(first, x, i), j)[0])
            torch.testing.assert_close(y[i,j], ref, atol=1e-12, rtol=1e-12)


@torch.no_grad()
def test_uniform_values_and_batch_independence():
    torch.manual_seed(43)
    first, last = SmallBlock(), SmallBlock()
    x = torch.randn(8, 5, 12)
    x[1:] = x[1:2].clone()
    read = lambda h: F.normalize(h, dim=-1)
    y, _ = grid(first, last, x, read)
    torch.testing.assert_close(y[1], y[2])
    torch.testing.assert_close(y[:,1], y[:,2])
    alone, _ = grid(first,last,x[:,2:3],read)
    torch.testing.assert_close(y[:,:,2:3], alone)
