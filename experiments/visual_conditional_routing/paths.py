"""P198. Matched readouts from one frozen pass."""
import torch as t
import torch.nn.functional as F
def center(x):return x-x.mean(-1,keepdim=True)

@t.inference_mode()
def encode(v,rgb,perm):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    for i in range(9):
        seq=blocks[i](seq)
        if i==8: e9=seq
    b10=blocks[9]
    x10=e9+b10.attention(b10.ln_1(e9))
    seq=x10+b10.mlp(b10.ln_2(x10))
    b=blocks[10]
    a=b.attention(b.ln_1(seq))
    prev=seq+a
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
    table=values(z)
    original=pool(natural,table)
    fp=pool(base,table)
    def linear(y):
        return (center(y)*v.ln_post.weight)@v.proj
    dn=F.linear(original+bv,W,att.out_proj.bias)
    df=F.linear(fp+bv,W,att.out_proj.bias)
    raw=linear(u[0])
    # Keep the integer batch size used by values().
    unit=lambda x:F.normalize(x,dim=-1)
    base=message(fp)
    proj,sham=isolate(base,raw)
    layer=blocks[10]
    def f(y):
        zz=b.ln_1(y)[1:].transpose(0,1)
        return message(pool(route(zz),values(zz)))
    plain=layer.mlp(layer.ln_2(seq))
    off=f(seq+plain)
    context=f(seq+update)
    shuffled=t.cat([prev[:1],seq[1:]+a[1:][perm]],0)
    placebo=f(seq+layer.mlp(layer.ln_2(shuffled)))
    # Only the evaluator computes counterfactual controls. One RGB pass.
    blocks_out=[]
    for h,t0 in zip(e9.transpose(0,1).split(8),seq.transpose(0,1).split(8)):
        blocks_out.append(routes(layer,t0,without(b10,h)))
    replay,key,value,both,null,diag=[f(t.cat(x,0).transpose(0,1))for x in zip(*blocks_out)]
    angle=transfer(replay,null,key)
    return t.stack([read(native[0]),base,proj,context,placebo,replay,key,value,both,null,angle,diag],1)

def heads(block,x):
    # x is [batch,...,positions,width]
    a=block.attn
    y=F.linear(block.ln_1(x),a.in_proj_weight,a.in_proj_bias)
    return [v.unflatten(-1,(12,64)).transpose(-2,-3) for v in y.chunk(3,-1)]

def without(b,x):
    # Delete only the single edge i -> j in layer 10 when recomputing j.
    # No renormalization by 1-a_ji, which could be zero in finite precision.
    q,k,v=heads(b,x);L=(q@k.transpose(-1,-2))/8
    def outputs():
        for start in range(1,50,7):
            mask=t.eye(50,device=x.device,dtype=t.bool)[start:start+7,None,:]
            logits=L.unsqueeze(2).masked_fill(mask,-t.inf)
            weights=F.pad(logits,(0,2),value=-t.inf).softmax(-1)[...,:50]
            a=weights@v.unsqueeze(2)
            a=a.permute(0,2,3,1,4).flatten(-2)
            h=x[:,None]+b.attn.out_proj(a)
            yield h+b.mlp(b.ln_2(h))
    return t.cat(list(outputs()),1)

def routes(b,x,c):
    # Receiver is i (1..49). Sender is j (0..49, including CLS).
    q,k,v=heads(b,x);q=q[:,:,1:,None,:]
    att=b.attn
    kv=F.linear(b.ln_1(c),att.in_proj_weight[768:],att.in_proj_bias[768:])
    kc,vc=[a.unflatten(-1,(12,64)).permute(0,3,1,2,4)for a in kv.chunk(2,-1)]
    self_edge=t.eye(50,device=x.device,dtype=t.bool)[1:]
    native=(q*k[:,:,None]).sum(-1)/8
    replaced=(q*kc).sum(-1)/8
    sel=t.where(self_edge,native,replaced)
    self_only=t.where(self_edge,replaced,native)
    val=t.where(self_edge[...,None],v[:,:,None],vc)
    # Cycle through the off-diagonal source IDs of each column j.
    nxt=t.arange(1,50,device=x.device)[:,None]%49
    nxt=(nxt+(nxt+1==t.arange(50,device=x.device)))%49
    substitute=kc[:,:,nxt,t.arange(50,device=x.device)]
    sham=t.where(self_edge,native,(q*substitute).sum(-1)/8)

    def result(logits,table):
        w=F.pad(logits,(0,2),value=-t.inf).softmax(-1)[...,:50]
        h=(w[...,None]*table).sum(-2).transpose(1,2).flatten(-2)
        y=x[:,1:]+att.out_proj(h)
        return t.cat([x[:,:1],y+b.mlp(b.ln_2(y))],1)
    return (result(native,v[:,:,None]),result(sel,v[:,:,None]),
            result(native,val),result(sel,val),result(sham,v[:,:,None]),
            result(self_only,v[:,:,None]))

def transfer(m,x,y):
    # Match angle to y while remaining in x's tangent direction at m.
    def dot(v):return (v*m).sum(-1,keepdim=True)
    c=dot(y)
    v=x-dot(x)*m
    u=F.normalize(v,dim=-1)
    sine=(y-c*m).norm(dim=-1,keepdim=True)
    return F.normalize(c*m+sine*u,dim=-1)

def rotate(x):
    return t.stack((-x[:,1::2],x[:,::2]),-1).flatten(1)

def isolate(f,r):
    unit=lambda x:F.normalize(x,dim=-1)
    dot=lambda x,y:(x*y).sum(-1,keepdim=True)
    x=unit(r)
    perp=f-dot(f,x)*x
    p=t.where(perp.norm(dim=-1,keepdim=True)>1e-6,unit(perp),f)
    j=rotate(x)
    y=j-dot(f,j)*f
    alt=t.where(y.norm(dim=-1,keepdim=True)>1e-6,unit(y),rotate(f))
    c=dot(p,f)
    return p,unit(c*f+(p-c*f).norm(dim=-1,keepdim=True)*alt)


PAIRED=((0,0),(1,1),(2,1),(1,3),(1,4),(5,5),(6,6),(7,7),(8,8),(9,9),(10,10),(6,1),(1,6),(11,11))

def compare(photos,q):
    return t.stack([(photos[:,j]*q[i]).sum(-1) for i,j in PAIRED])
