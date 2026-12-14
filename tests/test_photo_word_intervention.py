import torch
from torch import nn
from torch.nn import functional as F

from tf_sbir.photo_word_intervention import route


def make_block():
    model = nn.Module()
    model.attn = nn.MultiheadAttention(12,3).double()
    nn.init.normal_(model.attn.in_proj_bias)
    nn.init.normal_(model.attn.out_proj.bias)
    model.ln_1 = nn.LayerNorm(12).double()
    return model


@torch.no_grad()
def test_query_only_replaces_q_and_respects_attention_simplex():
    torch.manual_seed(42)
    b = make_block()
    x = torch.randn(8,4,12,dtype=torch.double)
    other = torch.randn_like(x[0])
    (c,m),(u,v),(d,z) = route(b,x,other)
    q = b.ln_1(torch.stack((x[0],other)))
    k = b.ln_1(x)
    y,a = b.attn(q,k,k,average_attn_weights=False)
    torch.testing.assert_close(c+m, x[0]+y[0])
    torch.testing.assert_close(u+v, x[0]+y[1])
    torch.testing.assert_close(d,c)
    orig, new = a[:,:,0,1:],a[:,:,1,1:]
    scale = orig.sum(2,keepdim=True)
    w = F.normalize(new,dim=-1,p=1)*scale
    val = F.linear(k[1:],b.attn.in_proj_weight.chunk(3)[2]).reshape(7,4,3,4)
    ref = torch.einsum("bhs,sbhd->bhd",w,val).flatten(1)
    torch.testing.assert_close(z,ref @ b.attn.out_proj.weight.T)


@torch.no_grad()
def test_query_invariance_to_other_photos_and_equal_states():
    torch.manual_seed(42)
    model = make_block()
    x = torch.randn(8,4,12,dtype=torch.double)
    states = route(model,x,x[0])
    alone = route(model,x[:,2:3],x[0,2:3])
    for a,b in zip(states,alone,strict=True):
        torch.testing.assert_close(a,states[0])
        torch.testing.assert_close(tuple(v[2:3] for v in a),b)
