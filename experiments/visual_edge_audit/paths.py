"""P92: isolate one attention-to-MLP edge. No parameter changes or hooks."""
import torch as t
from torch.nn.functional import normalize

@t.inference_mode()
def encode(v, rgb, perm):
    """Normalized RGB BCHW, returns [batch,6,dimension]. Fixed 12-block ViT."""
    z=v.conv1(rgb).flatten(2).transpose(1,2)
    z=t.cat((v.class_embedding.expand(len(z),1,-1),z),1)
    z=v.ln_pre(z+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12
    for i in range(10):z=blocks[i](z)
    b=blocks[10]
    h=z+b.attention(b.ln_1(z))
    u=h+b.mlp(b.ln_2(h))
    # Control: block 11, CLS only. Preserve all patch states. Recompute block 12 whole.
    ctrl=t.cat([h[:1]+b.mlp(b.ln_2(z[:1])),u[1:]],0)
    b=blocks[11]
    x=u[0];att=b.attention(b.ln_1(u));a=att[0]
    hidden=u+att; h=hidden[0]
    m=b.mlp(b.ln_2(hidden))[0]
    native=h+m
    path=h+b.mlp(b.ln_2(x))
    direct=x+m
    shuffle=h+b.mlp(b.ln_2(x+a.index_select(-1,perm)))
    def read(c):return normalize(v.ln_post(c)@v.proj,dim=-1)
    return t.stack([read(k) for k in (native,path,h,direct,b(ctrl)[0],shuffle)],1)

def compare(photos,q):
    def dot(p,x):return (p*x).sum(-1)
    return t.stack([dot(photos[:,0],q[0])] + [dot(photos[:,j if side!='Q' else 0],q[j if side!='P' else 0]) for side in ('Q','P','B') for j in range(1,6)])
