"""P199. Matched readouts from one frozen pass."""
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
    iso,metric,project,shuffle,white,tied=v.constant_maps
    pure=unit(v.ln_post(native[0])@iso)
    projected=unit((center(F.linear(fp,W))*v.ln_post.weight)@iso)
    return t.stack([read(native[0]),base,proj,context,placebo,pure,unit(base@metric),projected,
                    unit(base@project),unit(base@shuffle),unit(base@white),unit(base@tied)],1)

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

def gram(a):
    g=a.T@a
    return g/g.trace()

def heads(w,visual):
    p='visual.' if visual else ''
    f=p+'transformer.resblocks.11.'
    proj=w['visual.proj' if visual else 'text_projection'].double()
    end=w['visual.ln_post.weight' if visual else 'ln_final.weight'].double()
    m=proj*end[:,None]
    out=w[f+'attn.out_proj.weight'].double().T@(m-m.mean(0))
    gain=w[f+'ln_1.weight'].double()
    val=w[f+'attn.in_proj_weight'].double().chunk(3)[2].T*gain[:,None]
    val=val-val.mean(0)
    h=val.shape[1]//64
    # Independent, isotropic, centered input perturbations at the head reads.
    g=sum(o.T@(v.T@v)@o for v,o in zip(val.chunk(h,1),out.chunk(h,0)))
    return g/g.trace(),gram(val@out),gram(proj),proj

def solve(a,b):
    d,q=t.linalg.eigh((a+a.T)/2)
    assert d.min()>0
    u=q*d.sqrt()
    j=q*d.rsqrt()
    e,l=t.linalg.eigh((b+b.T)/2)
    assert e.min()>-1e-12
    _,s,vt=t.linalg.svd((e.clamp_min(0).sqrt()[:,None]*l.T)@u,full_matrices=False)
    y=j@vt.T
    x=(y*s)@y.T
    r=(x@a@x-b).norm()/b.norm()
    assert r<1e-7,r
    d,v=t.linalg.eigh((x+x.T)/2)
    z=(v*d.clamp_min(0).sqrt())@v.T
    assert ((z@z@a@z@z-b).norm()/b.norm())<1e-7
    return z

def operators(w):
    a,c,p,i=heads(w,True)
    b,d,q,j=heads(w,False)
    idx=t.randperm(512,generator=t.Generator().manual_seed(42))
    u=t.linalg.svd(i@j.T,full_matrices=False).U[:,150:-50]
    iso=u@(u.T@i)
    weights=(iso,solve(a,b),solve(p,q),solve(a,b[idx][:,idx]),solve(a,t.eye(512,dtype=a.dtype)/512),solve(c,d))
    assert all(t.isfinite(x).all() for x in weights)
    return tuple(x.float().contiguous() for x in weights)
