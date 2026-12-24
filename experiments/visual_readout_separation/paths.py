"""P108. Sixteen independent cosine rows, with one parameter-free replacement."""
import torch as t
import torch.nn.functional as F

def center(x):
    return x-x.mean(-1,keepdim=True)

def leakage(m,inv,gamma):
    return (inv-inv.mean(1,keepdim=True))*center(m.mean(1,keepdim=True))*gamma

def restore_scale(logit,new):
    a=center(logit)
    b=center(new)
    n=b.norm(dim=-1,keepdim=True)
    return t.where(n>0,b*(a.norm(dim=-1,keepdim=True)/n.clamp_min(1e-20)),a)

@t.inference_mode()
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for i in range(10):
        seq=blocks[i](seq)
    b=blocks[10]
    prev=seq+b.attention(b.ln_1(seq))
    update=b.mlp(b.ln_2(prev))
    u=prev+update
    b=blocks[11]
    norm=b.ln_1(u)
    first=u+b.attention(norm)
    native=first+b.mlp(b.ln_2(first))
    def read(x):
        return F.normalize(v.ln_post(x)@v.proj,dim=-1)
    def final(x):
        return read(x+b.mlp(b.ln_2(x)))
    x=u[1:].transpose(0,1)
    z=norm[1:].transpose(0,1)
    m=update[1:].transpose(0,1)
    gamma=b.ln_1.weight
    inv=(center(x).square().mean(-1,keepdim=True)+b.ln_1.eps).rsqrt()
    d=leakage(m,inv,gamma)
    old=leakage(prev[1:].transpose(0,1),inv,gamma)
    whole=center(m)*inv*gamma
    att=b.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    bq,_,bv=att.in_proj_bias.chunk(3)
    W=att.out_proj.weight
    n=len(z)
    init=v.ln_pre(v.class_embedding+v.positional_embedding[0])
    q0=F.linear(b.ln_1(init),wq,bq).reshape(12,64)
    bank=t.einsum('hc,hcw->hw',q0,wk.view(12,64,768))/8
    def route(x):
        return F.linear(x,bank).transpose(1,2)
    def values(x):
        return F.linear(x,wv).reshape(n,49,12,64).transpose(1,2)
    def pool(logit,table):
        return (logit.softmax(-1).unsqueeze(-2)@table).squeeze(-2).flatten(-2)
    def message(x):
        return F.normalize((center(F.linear(x,W))*v.ln_post.weight)@v.proj,dim=-1)
    def ar(x):
        return final(u[0]+F.linear(x+bv,W,att.out_proj.bias))
    q=F.linear(norm[0],wq,bq).reshape(n,12,64)
    key=F.linear(z,wk).reshape(n,49,12,64).transpose(1,2)
    natural=(q.unsqueeze(-2)@key.transpose(-1,-2)).squeeze(-2)/8
    base=route(z)
    shifted=route(z-d)
    table=values(z)
    alt=values(z-d)
    original=pool(natural,table)
    fp=pool(base,table)
    # All controls use the very same residual stream and projector.
    return t.stack([
        read(native[0]),message(fp),ar(original),ar(fp),message(original),read(first[0]),
        message(pool(shifted,table)),message(pool(base,alt)),message(pool(shifted,alt)),
        message(pool(route(z-d.index_select(1,perm)),table)),
        message(pool(restore_scale(base,shifted),table)),
        message(pool(route(z-old),table)),message(pool(route(z-whole),table)),
        message(pool(base,values(z-whole)))
    ],1)

def compare(photos,q):
    def cos(i,j):
        return (photos[:,j]*q[i]).sum(-1)
    return t.stack([cos(k,k) for k in range(7)]+[cos(6,1),cos(1,6)]
                   +[cos(k,k) for k in range(7,14)])
