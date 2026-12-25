"""P158. Matched readouts from one frozen pass."""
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
    # Keep the full final attention histogram. Only exchange its locations.
    X=b.ln_1(seq)[1:].transpose(0,1)
    Y=b.ln_1(prev)[1:].transpose(0,1)
    lx,ly,lz=map(route,(X,Y,z));vx,vy=map(values,(X,Y))
    def rawpool(l,v):return linear(F.linear(pool(l,v),W))
    G=linear(F.linear(F.linear(X,wv),W))
    A=G[:,:48]-G[:,48:]
    current=linear(F.linear(fp,W))
    d=rawpool(lz,vy-vx)
    dx=rawpool(lx,vy-vx)
    px,ex=project(A,t.stack([d,dx],1)).unbind(1)
    rot=project(rotate(A.flatten(0,1)).view_as(A),d[:,None])[:,0]
    restored=unit(current-(d-px))
    start=rawpool(lx,vx)
    return t.stack([read(native[0]),base,proj,context,placebo,
        unit(current-d),restored,unit(current-px),unit(current-(d-rot)),
        toward(base,restored,current-d),unit(start),unit(rawpool(lx,vy)),
        unit(start+ex),unit(start+dx-ex),unit(rawpool(ly,vy)),unit(rawpool(ly,vx)),
        unit(rawpool(lz,vx)),message(original)],1)

def project(A,d):
    h=A.double()
    eig,U=t.linalg.eigh(h@h.transpose(1,2))
    active=eig>eig[:,-1:]*512*t.finfo(h.dtype).eps
    V=(U.transpose(1,2)@h)*t.where(active,eig.clamp_min(1e-30).rsqrt(),0.)[:,:,None]
    return ((d.double()@V.transpose(1,2))@V).to(d.dtype)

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

PAIRED=((0,0),(1,1),(2,1),(1,3),(1,4),(1,5),(1,6),(1,7),(1,8),(1,9),(6,6),
        (10,10),(10,11),(11,10),(11,11),(10,12),(10,13),(15,15),(14,14),(6,1),(1,16),(17,17))

def compare(photos,q):
    return t.stack([(photos[:,j]*q[i]).sum(-1) for i,j in PAIRED])
