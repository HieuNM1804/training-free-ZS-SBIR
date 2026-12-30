"""V111 with exact P120 controls. Matched readouts from one frozen pass."""
import torch as t
import torch.nn.functional as F
def center(x):return x-x.mean(-1,keepdim=True)

@t.inference_mode()
def encode(v,rgb,perm,axis,query=False):
    seq=v.conv1(rgb).flatten(2).transpose(1,2)
    content=seq
    seq=t.cat((v.class_embedding.expand(len(seq),1,-1),seq),1)
    seq=v.ln_pre(seq+v.positional_embedding).permute(1,0,2)
    blocks=v.transformer.resblocks
    assert len(blocks)==12 and seq.shape[0]==50
    start=seq;history=[start]
    for i in range(10):
        seq=blocks[i](seq)
        if query:history.append(seq)
        if i==7: e8=seq
        if i==8: e9=seq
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
    second=t.cat([prev[:1],seq[1:]+a[1:][perm.argsort()]],0)
    inv=f(seq+layer.mlp(layer.ln_2(second)))
    def swap(target,guide):
        y=toward(base,target,guide)
        assert ((base*(y-target)).sum(-1).abs()<2e-6).all()
        return y
    assert ((base*(proj-sham)).sum(-1).abs()<2.e-6).all()
    feats=[read(native[0]),base,proj,context,placebo,swap(context,placebo),swap(context,inv),sham]
    seed=proj if query else feats[5]
    main=align(base,seed,axis)
    null=align(base,seed,rotate(axis))
    angle=swap_alt(seed,main,null)
    equal=isolate(seed,axis)[0]
    feats.extend([main,null,angle,align(seed,base,axis),equal])
    v104=change(seed,message(pool(-route(z),table)))
    v108=select(base,seed,raw)
    if query:
        stem=history[1] if query else blocks[0](start)
        priors=[]
        ref=start[:1,:1]
        for i in range(10):
            ref=blocks[i](ref)
            priors.append(ref)
        def edit(mode):
            y=stem
            for j,token in enumerate(priors,1):
                block=blocks[j]
                z=block.ln_1(y)
                delta=shift(block,z,token,mode,perm)
                msg=attend(block,z,delta)
                h=y+msg
                if j==10 and not query:
                    def ctx(a):return f(y+block.mlp(block.ln_2(y+a)))
                    return toward(f(h+block.mlp(block.ln_2(h))),ctx(msg),ctx(t.cat([msg[:1],msg[1:][perm]],0)))
                y=h+block.mlp(block.ln_2(h))
            return isolate(f(y),linear(y[0]))[0]
        main=edit('spatial')
        v105=main
        v107=seed
    else:
        v105=seed
        L=route(z)
        mass=L.softmax(-1).mean(1)
        c=cls_mass(layer,seq)
        def edit(g):
            bias=g.clamp_min(1.e-30).log()[:,None,:]
            anchor=message(pool(L+bias,table))
            if query:return isolate(anchor,raw)[0]
            def reread(y):
                z0=b.ln_1(y)[1:].transpose(0,1)
                return message(pool(route(z0)+bias,values(z0)))
            return toward(anchor,reread(seq+update),reread(seq+layer.mlp(layer.ln_2(shuffled))))
        main=edit(gate(mass,c))
        v107=main
    feats.extend([v104,v105,v107,v108])
    return t.stack(feats,1)

def change(x,d,sign=-1.):
    u=x+sign*(x*d).sum(-1,True)*d
    return t.where(u.norm(dim=-1,keepdim=True)>1e-6,F.normalize(u,dim=-1),x)


def shift(block,z,token,mode,perm):
    wq,wk,_=block.attn.in_proj_weight.chunk(3)
    bq=block.attn.in_proj_bias[:768]
    q=F.linear(z[1:],wq,bq).reshape(49,-1,12,64)
    diff=F.linear(block.ln_1(token)-z[:1],wk).reshape(1,-1,12,64)
    d=(q*diff).sum(-1).permute(1,2,0)/8
    if mode=='full':return d
    mean=d.mean(-1,True)
    if mode=='mean':return mean.expand_as(d)
    a=d-mean
    if mode=='null':return a[:,:,perm]
    if mode=='reverse':return -a
    assert mode=='spatial'
    return a

def attend(block,z,d):
    mask=F.pad(d.reshape(-1,49,1),(0,49,1,0))
    return block.attn(z,z,z,attn_mask=mask,need_weights=False)[0]


def gate(a,c):
    return (c/a.clamp_min(1.e-30)).clamp(max=1.)

def cls_mass(layer,seq):
    z=layer.ln_1(seq).transpose(0,1)
    wq,wk,_=layer.attn.in_proj_weight.chunk(3)
    bq,bk,_=layer.attn.in_proj_bias.chunk(3)
    q=F.linear(z[:,0],wq,bq).reshape(-1,12,1,64)
    k=F.linear(z[:,1:],wk,bk).reshape(-1,49,12,64).transpose(1,2)
    return (((q*k).sum(-1)/8).softmax(-1)).mean(1)


def select(x,y,c):
    return t.where(((x-y)*c).sum(-1,True)>0,x,y)



def align(x,y,a):
    c=(x*a).sum(-1,True).clamp(-1,1)
    b=y-(y*a).sum(-1,True)*a
    z=c*a+(1-c.square()).clamp_min(0).sqrt()*F.normalize(b,dim=-1)
    return t.where(b.norm(dim=-1,keepdim=True)>1e-6,F.normalize(z,dim=-1),x)

@t.inference_mode()
def static_axis(v):
    h=v.positional_embedding.clone()
    h[0]+=v.class_embedding
    h=v.ln_pre(h)[:,None,:]
    for block in v.transformer.resblocks[:11]:h=block(h)
    b=v.transformer.resblocks[11];att=b.attn
    wq,wk,wv=att.in_proj_weight.chunk(3)
    q=F.linear(b.ln_1(v.ln_pre(v.class_embedding+v.positional_embedding[0])),wq,att.in_proj_bias[:768]).view(12,1,64)
    z=b.ln_1(h[1:,0]);head=lambda m:F.linear(z,m).view(49,12,64).transpose(0,1)
    value=(((q*head(wk)).sum(-1)/8).softmax(-1)[:,None,:]@head(wv)).reshape(1,768)
    read=lambda x:(center(x)*v.ln_post.weight)@v.proj
    return isolate(F.normalize(read(F.linear(value,att.out_proj.weight)),dim=-1),read(h[0]))[0]

def swap_alt(x,target,null):
    z=toward(x,target,null)
    assert ((x*(z-target)).sum(-1).abs()<3e-6).all()
    return z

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


def toward(base,target,mean):
    dot=lambda x,y:(x*y).sum(-1,True)
    c=dot(base,target)
    y=mean-dot(base,mean)*base
    tdir=t.where(y.norm(dim=-1,keepdim=True)>1.e-6,F.normalize(y,dim=-1),rotate(base))
    return F.normalize(c*base+(target-c*base).norm(dim=-1,keepdim=True)*tdir,dim=-1)

PAIRED=((0,0),(1,1),(2,1),(1,3),(1,4),(1,5),(1,6),
        (2,8),(8,5),(2,8),(8,0),(0,8),(2,3),(2,9),(2,10),(2,11),(2,3),
        (2,5),(2,4),(2,12),(8,8),(13,13),(14,5),(2,15),(2,16))
def compare(photos,q):
    return t.stack([(photos[:,j]*q[i]).sum(-1) for i,j in PAIRED])


@t.inference_mode()
def dense_codes(v, rgb):
    # Single pass per condition. Each phase sees precisely its own keys and CLS.
    def grow(a):return F.interpolate(a,(13,13),mode='bilinear',align_corners=True)
    x=F.conv2d(rgb,v.conv1.weight,stride=16)
    pos=grow(v.positional_embedding[1:].T.reshape(1,768,7,7))
    cls=v.class_embedding+v.positional_embedding[0]
    g=t.arange(13,device=x.device)
    ij=t.cartesian_prod(g,g)
    phase=((ij[:,None]-ij[None,:]).remainder(2)==0).all(-1)
    # Each original 16x16 cell divides its area among all windows covering it.
    count=t.ones(14,device=x.device)*2; count[[0,-1]]=1
    area=(count[:-1].reciprocal()+count[1:].reciprocal())/2
    mass=t.outer(area,area).flatten()
    assert mass.sum()==49
    perm=t.randperm(169,generator=t.Generator().manual_seed(42)).to(x.device)
    def read(data,measure):
        weights=t.ones(170,170,device=x.device)
        weights[1:,1:]=phase
        weights[:,1:]*=measure
        weights[:,0]=weights[:,1:].sum(1)/49
        bias=weights.log()
        y=(data+pos).flatten(2).permute(2,0,1)
        y=v.ln_pre(t.cat((cls.expand(1,len(data),-1),y)))
        for block in v.transformer.resblocks[:11]:
            a=block.ln_1(y)
            y=y+block.attn(a,a,a,attn_mask=bias,need_weights=False)[0]
            y=y+block.mlp(block.ln_2(y))
        block=v.transformer.resblocks[11]; att=block.attn
        wq,wk,wv=att.in_proj_weight.chunk(3)
        q=F.linear(block.ln_1(v.ln_pre(cls)),wq,att.in_proj_bias[:768]).reshape(12,64)
        bank=t.einsum('hc,hcw->hw',q,wk.reshape(12,64,768))/8
        z=block.ln_1(y)[1:].transpose(0,1)
        values=F.linear(z,wv).reshape(len(data),169,12,64).transpose(1,2)
        a=(F.linear(z,bank).transpose(1,2)+measure.log()).softmax(-1)
        out=(a.unsqueeze(-2)@values).flatten(1)
        return F.normalize((center(F.linear(out,att.out_proj.weight))*v.ln_post.weight)@v.proj,dim=-1)
    return t.stack((read(x,t.ones_like(mass)),read(x,mass),read(grow(x[:,:,::2,::2]),mass),read(x,mass[perm])),1)
